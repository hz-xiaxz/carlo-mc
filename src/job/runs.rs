//! Several Markov chains ("runs") per task under dynamic scheduling.
//!
//! With [`Runner::max_runs_per_task`](crate::Runner::max_runs_per_task) above 1, a worker
//! that finds no unclaimed task joins a running one instead of going idle: it starts
//! another run (`run0002`, `run0003`, ...) with its own seed, thermalizes it, and
//! measures. Every run writes `runNNNN.progress` when it renews its claim and stops once
//! the measurement sweeps of all runs together reach `task.sweeps`. The last run to
//! finish concatenates the bins of all run checkpoints into the task result
//! (`run0001.result.h5` plus the `run0001.done` marker, as for a single run) and deletes
//! the per-run files. A run that measures all of `task.sweeps` by itself finishes the
//! task exactly as without multi-run support. A merged result records
//! `measurement_sweeps = task.sweeps`; the runs usually measure slightly more, and the
//! actual total and the number of runs are in its metadata (`carlo_measured_sweeps`,
//! `carlo_runs`).
//!
//! Joining costs one thermalization per extra run, so a helper is added only while the
//! work left after it thermalizes would give every run at least
//! `max(thermalization / 2, binsize)` measurement sweeps. Results with several runs
//! depend on timing and are therefore not bit-reproducible.
use super::{
    paths::{atomic_write, task_path},
    runner::{claim_is_stale, read_claim, run_state_path},
    GenericJobError, Task,
};
use serde::{Deserialize, Serialize};
use std::{
    collections::BTreeMap,
    fs,
    path::{Path, PathBuf},
    time::Duration,
};

const PROGRESS_SCHEMA_VERSION: u32 = 1;
const GAMMA: u64 = 0x9E3779B97F4A7C15;

/// Progress of one run, as last reported by its owner.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct RunProgress {
    schema_version: u32,
    pub thermalization_sweeps: usize,
    pub measurement_sweeps: usize,
    /// The run reached its target; its checkpoint holds its final bins.
    pub finished: bool,
}

pub(crate) fn progress_path(root: &Path, task_index: usize, run_index: usize) -> PathBuf {
    run_state_path(root, task_index, run_index, "progress")
}

pub(crate) fn merge_lock_path(root: &Path, task_index: usize) -> PathBuf {
    task_path(root, task_index).join("merge.lock")
}

pub(crate) fn read_progress(path: &Path) -> Result<Option<RunProgress>, GenericJobError> {
    let payload = match fs::read(path) {
        Ok(payload) => payload,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(error) => return Err(GenericJobError::io("read run progress", path, error)),
    };
    let progress: RunProgress =
        serde_json::from_slice(&payload).map_err(|_| GenericJobError::Schema {
            path: path.into(),
            reason: "invalid run progress",
        })?;
    if progress.schema_version != PROGRESS_SCHEMA_VERSION {
        return Err(GenericJobError::Schema {
            path: path.into(),
            reason: "invalid run progress",
        });
    }
    Ok(Some(progress))
}

pub(crate) fn write_progress(
    path: &Path,
    thermalization_sweeps: usize,
    measurement_sweeps: usize,
    finished: bool,
) -> Result<(), GenericJobError> {
    let progress = RunProgress {
        schema_version: PROGRESS_SCHEMA_VERSION,
        thermalization_sweeps,
        measurement_sweeps,
        finished,
    };
    let payload =
        serde_json::to_vec(&progress).map_err(|error| GenericJobError::json(Some(path), error))?;
    atomic_write(path, &payload)
}

/// RNG seed of run `run_index`: the task seed for the first run, a mixed seed otherwise.
pub(crate) fn run_seed(seed: u64, run_index: usize) -> u64 {
    if run_index == 0 {
        return seed;
    }
    let mut value = seed ^ GAMMA.wrapping_mul(run_index as u64);
    value = (value ^ (value >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
    value = (value ^ (value >> 27)).wrapping_mul(0x94D049BB133111EB);
    value ^ (value >> 31)
}

/// What the files of one run say about it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct RunInfo {
    pub index: usize,
    /// Someone holds a claim on the run that is not stale.
    pub live: bool,
    pub progress: Option<RunProgress>,
}

impl RunInfo {
    pub fn finished(&self) -> bool {
        self.progress.is_some_and(|p| p.finished)
    }
    pub fn measured(&self) -> usize {
        self.progress.map_or(0, |p| p.measurement_sweeps)
    }
}

/// Every run of a task that left a claim, checkpoint, or progress file, by run index.
pub(crate) fn list_runs(
    root: &Path,
    task_index: usize,
    stale_after: Duration,
) -> Result<Vec<RunInfo>, GenericJobError> {
    let dir = task_path(root, task_index);
    let entries = match fs::read_dir(&dir) {
        Ok(entries) => entries,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(vec![]),
        Err(error) => return Err(GenericJobError::io("list task runs", &dir, error)),
    };
    let mut indices = BTreeMap::new();
    for entry in entries {
        let entry = entry.map_err(|error| GenericJobError::io("list task runs", &dir, error))?;
        let name = entry.file_name();
        let Some(name) = name.to_str() else { continue };
        let Some((run, kind)) = name
            .strip_prefix("run")
            .and_then(|rest| rest.split_once('.'))
        else {
            continue;
        };
        if !matches!(kind, "claim" | "dump.h5" | "progress") || run.len() != 4 {
            continue;
        }
        if let Ok(number) = run.parse::<usize>() {
            if number > 0 {
                indices.insert(number - 1, ());
            }
        }
    }
    indices
        .into_keys()
        .map(|index| {
            let claim_path = run_state_path(root, task_index, index, "claim");
            let live = match read_claim(&claim_path)? {
                Some(claim) => !claim_is_stale(&claim_path, &claim, stale_after)?,
                None => false,
            };
            Ok(RunInfo {
                index,
                live,
                progress: read_progress(&progress_path(root, task_index, index))?,
            })
        })
        .collect()
}

/// Runs of a task that nobody is working on and that still have work to do.
pub(crate) fn resumable(runs: &[RunInfo]) -> impl Iterator<Item = usize> + '_ {
    runs.iter()
        .filter(|run| !run.live && !run.finished())
        .map(|run| run.index)
}

/// Every run has finished, so the task only waits for its bins to be merged.
pub(crate) fn all_finished(runs: &[RunInfo]) -> bool {
    !runs.is_empty() && runs.iter().all(|run| run.finished() && !run.live)
}

/// How many extra runs are worth starting on a task now (0 if none).
///
/// Measuring runs keep going while a new run thermalizes, so a new run only helps if the
/// sweeps left after that still give every run a share of at least
/// `max(thermalization / 2, binsize, 1)`.
pub(crate) fn helper_slots<P>(task: &Task<P>, runs: &[RunInfo], max_runs: usize) -> usize {
    if runs.is_empty() || runs.len() >= max_runs || resumable(runs).next().is_some() {
        return 0;
    }
    let measured: usize = runs.iter().map(RunInfo::measured).sum();
    let remaining = task.sweeps.saturating_sub(measured);
    let active: Vec<&RunInfo> = runs.iter().filter(|r| r.live && !r.finished()).collect();
    if active.is_empty() {
        return 0;
    }
    let measuring = active
        .iter()
        .filter(|r| {
            r.progress
                .is_some_and(|p| p.thermalization_sweeps >= task.thermalization)
        })
        .count();
    let projected = remaining.saturating_sub(measuring.saturating_mul(task.thermalization));
    let min_share = (task.thermalization / 2).max(task.binsize).max(1);
    (projected / min_share)
        .saturating_sub(active.len())
        .min(max_runs - runs.len())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn run(index: usize, live: bool, therm: usize, meas: usize, finished: bool) -> RunInfo {
        RunInfo {
            index,
            live,
            progress: Some(RunProgress {
                schema_version: PROGRESS_SCHEMA_VERSION,
                thermalization_sweeps: therm,
                measurement_sweeps: meas,
                finished,
            }),
        }
    }

    #[test]
    fn seeds_keep_the_first_run_and_differ_between_runs() {
        assert_eq!(run_seed(42, 0), 42);
        assert_ne!(run_seed(42, 1), 42);
        assert_ne!(run_seed(42, 1), run_seed(42, 2));
        assert_ne!(run_seed(42, 1), run_seed(43, 1));
    }

    #[test]
    fn helper_slots_follow_the_remaining_work() {
        let task = Task::new("t", ())
            .sweeps(10_000)
            .thermalization(2_000)
            .binsize(100);
        // one run 3000 sweeps into measurement: 7000 left, 5000 after a helper thermalizes,
        // so up to five runs of at least 1000 sweeps each, i.e. four helpers
        let one = [run(0, true, 2_000, 3_000, false)];
        assert_eq!(helper_slots(&task, &one, 16), 4);
        assert_eq!(helper_slots(&task, &one, 3), 2);
        assert_eq!(helper_slots(&task, &one, 1), 0);
        // almost done: nothing left after a helper would thermalize
        let late = [run(0, true, 2_000, 8_500, false)];
        assert_eq!(helper_slots(&task, &late, 16), 0);
        // a released run is resumed first, no helper
        let released = [
            run(0, true, 2_000, 1_000, false),
            run(1, false, 500, 0, false),
        ];
        assert_eq!(helper_slots(&task, &released, 16), 0);
        // nobody working on it (not started or all finished)
        assert_eq!(helper_slots(&task, &[], 16), 0);
        assert_eq!(
            helper_slots(&task, &[run(0, false, 2_000, 10_000, true)], 16),
            0
        );
    }

    #[test]
    fn listing_reads_run_files_only() {
        let dir = super::super::paths::temp_dir("runs-list");
        let task = task_path(&dir, 0);
        fs::create_dir_all(&task).unwrap();
        for name in [
            "run0001.dump.h5",
            "run0001.result.h5",
            "run0001.done",
            "run0003.claim.stale.1.2",
            "run0002.heartbeat",
            "merge.lock",
        ] {
            fs::write(task.join(name), b"x").unwrap();
        }
        write_progress(&progress_path(&dir, 0, 3), 5, 7, true).unwrap();
        let runs = list_runs(&dir, 0, Duration::from_secs(60)).unwrap();
        assert_eq!(runs.iter().map(|r| r.index).collect::<Vec<_>>(), vec![0, 3]);
        assert!(runs[0].progress.is_none() && !runs[0].live);
        assert!(runs[1].finished() && runs[1].measured() == 7);
        fs::remove_dir_all(dir).unwrap();
    }
}
