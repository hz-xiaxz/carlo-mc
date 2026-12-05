//! Load-aware worker pool: many dynamic-scheduling workers in one process.
//!
//! [`Pool::run`] runs worker threads that each call [`Runner::run`] with dynamic
//! scheduling, and adjusts how many run. With [`PoolOptions::load_aware`] it measures
//! how many runnable threads the rest of the machine has (Linux `/proc/stat`
//! `procs_running`) and keeps `cores - others - margin` workers, clamped to
//! `[min_workers, max_workers]`. Shrinking is cooperative: the newest workers get a
//! [`StopFlag`], finish their sweep, checkpoint, and release their claim, so the task
//! resumes elsewhere at once and no sweeps are lost.
use super::{
    GenericJobError, Job, JobAssignment, JobResult, MonteCarlo, RunOptions, Runner, StopFlag,
    TaskResult,
};
use std::{
    collections::BTreeMap,
    path::PathBuf,
    thread,
    time::{Duration, Instant},
};

/// Configuration for [`Pool`].
#[derive(Debug, Clone, PartialEq)]
pub struct PoolOptions {
    /// Upper bound on concurrent workers.
    pub max_workers: usize,
    /// Lower bound on concurrent workers while claimable work remains.
    pub min_workers: usize,
    /// Track the load of other processes (Linux only; elsewhere `max_workers` is used).
    pub load_aware: bool,
    /// Cores left free on top of the measured load of other processes.
    pub margin: usize,
    /// Excess over the target tolerated before workers are stopped.
    pub hysteresis: usize,
    /// Consecutive over-target checks required before stopping workers.
    pub patience: usize,
    /// Interval between load checks.
    pub period: Duration,
    /// Number of one-second samples averaged per load check (within `period`).
    pub samples: usize,
    /// Optional file holding an integer that overrides `max_workers` at runtime.
    pub cap_file: Option<PathBuf>,
    /// Print one status line per check to stderr.
    pub verbose: bool,
}

impl Default for PoolOptions {
    fn default() -> Self {
        let cores = thread::available_parallelism().map_or(1, usize::from);
        Self {
            max_workers: cores,
            min_workers: 1,
            load_aware: true,
            margin: 2,
            hysteresis: 2,
            patience: 2,
            period: Duration::from_secs(30),
            samples: 10,
            cap_file: None,
            verbose: true,
        }
    }
}

/// Runs a job with a load-aware set of dynamic-scheduling worker threads.
#[derive(Debug)]
pub struct Pool<'r, M: MonteCarlo> {
    runner: &'r Runner<M>,
    options: PoolOptions,
}

struct Worker<'scope, P, E> {
    stop: StopFlag,
    handle: thread::ScopedJoinHandle<'scope, Result<Vec<TaskResult<P, E>>, GenericJobError>>,
}

fn procs_running() -> Option<usize> {
    let stat = std::fs::read_to_string("/proc/stat").ok()?;
    stat.lines()
        .find_map(|line| line.strip_prefix("procs_running"))
        .and_then(|value| value.trim().parse().ok())
}

impl<'r, M> Pool<'r, M>
where
    M: MonteCarlo,
    M::Parameters: Send + Sync,
    M::Estimate: Send,
{
    /// Creates a pool around a runner, which must use dynamic scheduling.
    pub fn new(runner: &'r Runner<M>, options: PoolOptions) -> Self {
        Self { runner, options }
    }

    fn cap(&self) -> usize {
        self.options
            .cap_file
            .as_ref()
            .and_then(|path| std::fs::read_to_string(path).ok())
            .and_then(|text| text.trim().parse().ok())
            .unwrap_or(self.options.max_workers)
    }

    /// Runs until no claimable task is left and every worker has finished.
    ///
    /// `o` must set `checkpoint_dir`; its `output_path`, `assignment`, and `stop` are
    /// managed by the pool (workers write no per-thread output). Returns the tasks
    /// completed by this pool, as rank 0 of 1; if `o.output_path` is set, that result
    /// is also written there. Tasks finished by earlier runs are not included: resume
    /// them with a static [`Runner::run`] (`resume: true`) to collect everything.
    pub fn run(
        &self,
        job: &Job<M>,
        o: &RunOptions,
    ) -> Result<JobResult<M::Parameters, M::Estimate>, GenericJobError> {
        let dir = o
            .checkpoint_dir
            .clone()
            .ok_or(GenericJobError::Merge("pool requires checkpoint_dir"))?;
        if self.runner.scheduling_mode() != super::Scheduling::Dynamic {
            return Err(GenericJobError::Merge(
                "pool requires a dynamic-scheduling runner",
            ));
        }
        let cores = thread::available_parallelism().map_or(1, usize::from);
        let opts = &self.options;
        let mut done: BTreeMap<usize, TaskResult<M::Parameters, M::Estimate>> = BTreeMap::new();
        let mut first_error: Option<GenericJobError> = None;
        thread::scope(|scope| {
            let mut workers: Vec<Worker<'_, M::Parameters, M::Estimate>> = Vec::new();
            let mut over = 0;
            loop {
                let started = Instant::now();
                // reap finished workers
                let mut i = 0;
                while i < workers.len() {
                    if workers[i].handle.is_finished() {
                        let w = workers.remove(i);
                        match w.handle.join().expect("worker thread panicked") {
                            Ok(tasks) => {
                                for t in tasks.into_iter().filter(|t| t.completed) {
                                    done.insert(t.task_index, t);
                                }
                            }
                            Err(e) => {
                                first_error.get_or_insert(e);
                            }
                        }
                    } else {
                        i += 1;
                    }
                }
                if first_error.is_some() {
                    workers.iter().for_each(|w| w.stop.stop());
                    for w in workers.drain(..) {
                        let _ = w.handle.join();
                    }
                    break;
                }
                let claimable = match self.runner.claimable_tasks(job, &dir) {
                    Ok(n) => n,
                    Err(e) => {
                        first_error = Some(e);
                        continue;
                    }
                };
                if claimable == 0 && workers.is_empty() {
                    break;
                }
                // load measurement
                let cap = self.cap().max(opts.min_workers);
                let (target, others) = match (opts.load_aware, opts.samples > 0) {
                    (true, true) if procs_running().is_some() => {
                        let mut sum = 0usize;
                        for k in 0..opts.samples {
                            if k > 0 {
                                thread::sleep(Duration::from_secs(1));
                            }
                            sum += procs_running().unwrap_or(0);
                        }
                        // the sampling thread itself is running while it reads
                        let mean = sum as f64 / opts.samples as f64 - 1.0;
                        let others = (mean - workers.len() as f64).max(0.0);
                        let free = cores as f64 - others - opts.margin as f64;
                        (
                            (free.floor().max(0.0) as usize).clamp(opts.min_workers, cap),
                            others,
                        )
                    }
                    _ => (cap, 0.0),
                };
                // workers already asked to stop are winding down; do not count them
                let active = workers.iter().filter(|w| !w.stop.is_set()).count();
                let stopping = workers.len() - active;
                let mut action = String::new();
                if active < target && claimable > 0 {
                    over = 0;
                    let k = (target - active).min(claimable);
                    for _ in 0..k {
                        let stop = StopFlag::new();
                        let worker_options = RunOptions {
                            assignment: Some(JobAssignment::single()),
                            output_path: None,
                            stop: Some(stop.clone()),
                            ..o.clone()
                        };
                        let runner = self.runner;
                        let handle = scope.spawn(move || {
                            runner.run(job, &worker_options).map(|r| r.result.tasks)
                        });
                        workers.push(Worker { stop, handle });
                    }
                    action = format!("+{k}");
                } else if active > target + opts.hysteresis {
                    over += 1;
                    if over >= opts.patience.max(1) {
                        let k = active - target;
                        for w in workers.iter().rev().filter(|w| !w.stop.is_set()).take(k) {
                            w.stop.stop();
                        }
                        action = format!("-{k} (checkpoint and release)");
                        over = 0;
                    }
                } else {
                    over = 0;
                }
                if opts.verbose {
                    let completed = self.runner.completed_tasks(job, &dir).unwrap_or(done.len());
                    eprintln!(
                        "[pool] others={others:.1} workers={active} stopping={stopping} target={target} claimable={claimable} completed={completed} {action}"
                    );
                }
                let elapsed = started.elapsed();
                if elapsed < opts.period {
                    thread::sleep(opts.period - elapsed);
                }
            }
        });
        if let Some(e) = first_error {
            return Err(e);
        }
        let result = JobResult {
            job_name: job.name.clone(),
            rank: 0,
            world_size: 1,
            tasks: done.into_values().collect(),
        };
        if let Some(path) = &o.output_path {
            if path.extension().and_then(|x| x.to_str()) == Some("h5") {
                result.write_hdf5(path)?;
            } else {
                result.write_json(path)?;
            }
        }
        Ok(result)
    }
}

#[cfg(test)]
mod tests {
    use super::super::paths::temp_dir;
    use super::*;
    use crate::{Context, Task};
    use rand::RngExt;
    use serde::{Deserialize, Serialize};
    use std::{convert::Infallible, fs, sync::OnceLock};

    #[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
    struct P;
    /// Random-walk model, so a resumed run must restore model state and RNG exactly.
    #[derive(Serialize, Deserialize)]
    struct M {
        x: f64,
        sweeps: usize,
    }
    static STOP_AT: OnceLock<(usize, StopFlag)> = OnceLock::new();
    impl MonteCarlo for M {
        type Parameters = P;
        type Error = Infallible;
        type Estimate = crate::Estimate;
        fn new(_: &P) -> Result<Self, Infallible> {
            Ok(Self { x: 0.0, sweeps: 0 })
        }
        fn init(&mut self, _: &mut Context) -> Result<(), Infallible> {
            Ok(())
        }
        fn sweep(&mut self, c: &mut Context) -> Result<(), Infallible> {
            self.x += c.rng.random::<f64>() - 0.5;
            self.sweeps += 1;
            if let Some((at, flag)) = STOP_AT.get() {
                if self.sweeps == *at {
                    flag.stop();
                }
            }
            Ok(())
        }
        fn measure(&mut self, c: &mut Context) -> Result<(), Infallible> {
            c.measure("x", self.x).unwrap();
            Ok(())
        }
    }

    fn job(n: usize) -> Job<M> {
        Job::new(
            "pool",
            (0..n)
                .map(|i| {
                    Task::new(format!("t{i}"), P)
                        .thermalization(3)
                        .sweeps(40)
                        .binsize(4)
                        .seed(i as u64)
                })
                .collect(),
        )
    }

    #[test]
    fn stop_flag_checkpoints_releases_and_resumes_exactly() {
        let reference = Runner::new()
            .run(&job(1), &RunOptions::default())
            .unwrap()
            .result
            .tasks;
        let dir = temp_dir("pool-stop");
        let flag = StopFlag::new();
        STOP_AT.set((17, flag.clone())).ok().unwrap();
        let runner = Runner::<M>::new().dynamic();
        let options = RunOptions {
            checkpoint_dir: Some(dir.clone()),
            stop: Some(flag.clone()),
            ..RunOptions::default()
        };
        let first = runner.run(&job(1), &options).unwrap();
        assert!(first.stopped_early);
        assert!(!first.result.tasks[0].completed);
        // claim released at once (not merely stale), so the task is claimable again
        assert_eq!(runner.claimable_tasks(&job(1), &dir).unwrap(), 1);
        let resumed = runner
            .run(
                &job(1),
                &RunOptions {
                    checkpoint_dir: Some(dir.clone()),
                    ..RunOptions::default()
                },
            )
            .unwrap();
        assert_eq!(resumed.result.tasks, reference);
        assert_eq!(runner.claimable_tasks(&job(1), &dir).unwrap(), 0);
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn pool_completes_every_task_once() {
        let dir = temp_dir("pool-run");
        let runner = Runner::<M>::new().dynamic();
        let options = PoolOptions {
            max_workers: 3,
            load_aware: false,
            period: Duration::from_millis(20),
            verbose: false,
            ..PoolOptions::default()
        };
        let result = Pool::new(&runner, options)
            .run(
                &job(7),
                &RunOptions {
                    checkpoint_dir: Some(dir.clone()),
                    ..RunOptions::default()
                },
            )
            .unwrap();
        assert_eq!(
            result
                .tasks
                .iter()
                .map(|t| t.task_index)
                .collect::<Vec<_>>(),
            (0..7).collect::<Vec<_>>()
        );
        let serial = Runner::new()
            .run(&job(7), &RunOptions::default())
            .unwrap()
            .result;
        assert_eq!(result.tasks, serial.tasks);
        fs::remove_dir_all(dir).unwrap();
    }

    #[derive(Serialize, Deserialize)]
    struct Slow;
    impl MonteCarlo for Slow {
        type Parameters = P;
        type Error = Infallible;
        type Estimate = crate::Estimate;
        fn new(_: &P) -> Result<Self, Infallible> {
            Ok(Slow)
        }
        fn init(&mut self, _: &mut Context) -> Result<(), Infallible> {
            Ok(())
        }
        fn sweep(&mut self, _: &mut Context) -> Result<(), Infallible> {
            thread::sleep(Duration::from_millis(1));
            Ok(())
        }
        fn measure(&mut self, c: &mut Context) -> Result<(), Infallible> {
            c.measure("one", 1.0).unwrap();
            Ok(())
        }
    }

    #[test]
    fn idle_workers_join_the_last_task_as_extra_runs() {
        let dir = temp_dir("pool-multi-run");
        let job = Job::<Slow>::new(
            "pool",
            vec![Task::new("t", P).thermalization(10).sweeps(400).binsize(10)],
        );
        let runner = Runner::<Slow>::new()
            .dynamic()
            .stale_claim_after(Duration::from_millis(400))
            .max_runs_per_task(4);
        let options = PoolOptions {
            max_workers: 4,
            load_aware: false,
            period: Duration::from_millis(20),
            verbose: false,
            ..PoolOptions::default()
        };
        let result = Pool::new(&runner, options)
            .run(
                &job,
                &RunOptions {
                    checkpoint_dir: Some(dir.clone()),
                    ..RunOptions::default()
                },
            )
            .unwrap();
        assert_eq!(result.tasks.len(), 1);
        let task = &result.tasks[0];
        assert!(task.completed && task.measurement_sweeps == 400);
        assert!(task.metadata["carlo_runs"] >= 2.0, "{:?}", task.metadata);
        assert_eq!(task.observables["one"].mean, 1.0);
        assert_eq!(runner.completed_tasks(&job, &dir).unwrap(), 1);
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn shrinking_via_cap_file_loses_nothing() {
        let dir = temp_dir("pool-shrink");
        fs::create_dir_all(&dir).unwrap();
        let cap = dir.join("cap");
        fs::write(&cap, "4").unwrap();
        let long = |n: usize| -> Job<M> {
            Job::new(
                "shrink",
                (0..n)
                    .map(|i| {
                        Task::new(format!("t{i}"), P)
                            .thermalization(10)
                            .sweeps(400_000)
                            .binsize(1000)
                            .seed(i as u64)
                    })
                    .collect(),
            )
        };
        let runner = Runner::<M>::new().dynamic();
        let options = PoolOptions {
            max_workers: 4,
            load_aware: false,
            hysteresis: 0,
            patience: 1,
            period: Duration::from_millis(5),
            cap_file: Some(cap.clone()),
            verbose: false,
            ..PoolOptions::default()
        };
        let result = thread::scope(|s| {
            s.spawn(|| {
                thread::sleep(Duration::from_millis(15));
                fs::write(&cap, "1").unwrap();
            });
            Pool::new(&runner, options)
                .run(
                    &long(6),
                    &RunOptions {
                        checkpoint_dir: Some(dir.clone()),
                        checkpoint_interval: 50_000,
                        ..RunOptions::default()
                    },
                )
                .unwrap()
        });
        let serial = Runner::new()
            .run(&long(6), &RunOptions::default())
            .unwrap()
            .result;
        assert_eq!(result.tasks.len(), serial.tasks.len());
        for (a, b) in result.tasks.iter().zip(&serial.tasks) {
            assert!(
                a == b,
                "task {} differs: pool mean {} sweeps {}/{} vs serial mean {} sweeps {}/{}",
                a.task_index,
                a.observables["x"].mean,
                a.thermalization_sweeps,
                a.measurement_sweeps,
                b.observables["x"].mean,
                b.thermalization_sweeps,
                b.measurement_sweeps
            );
        }
        fs::remove_dir_all(dir).unwrap();
    }
}
