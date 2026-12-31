//! The stop check of [`Config::astar_until`].

use core::cell::Cell;

use decoupled_search::{Config, Factoring, HMax, Outcome};
use sas_plus::Task;
use sas_plus::random::{RandomTaskParams, random_task};

/// Runs A* on `task` with a stop check that says yes from question number
/// `limit` on. Returns the outcome and how often the check was asked.
fn run(task: &Task, limit: usize) -> (Outcome, usize) {
    let asked = Cell::new(0);
    let stop = |_: &_| {
        asked.set(asked.get() + 1);
        asked.get() > limit
    };
    let outcome = Config::default()
        .astar_until(task, &Factoring::auto(task), &HMax::new(task), stop)
        .expect("supported");

    (outcome, asked.get())
}

/// Wherever the check says yes, the search ends right there and says so, and
/// a plan it returns is valid. Without a yes, it is ordinary A*.
#[test]
fn stops_at_any_point() {
    let mut early_plans = 0;
    let mut unsolvable_stopped = 0;
    for seed in 0..40 {
        let task = random_task(seed, RandomTaskParams::default());
        let (full, questions) = run(&task, usize::MAX);
        let astar = Config::default().astar(&task, &Factoring::auto(&task), &HMax::new(&task));
        assert_eq!(Ok(&full), astar.as_ref(), "seed {seed}");
        assert!(!full.stopped, "seed {seed}");

        for limit in (0..questions).step_by(questions / 20 + 1) {
            let (outcome, asked) = run(&task, limit);
            assert!(outcome.stopped, "seed {seed}, limit {limit}");
            assert_eq!(asked, limit + 1, "seed {seed}: asked after the stop");

            // The plan alone does not tell this outcome from the full search's.
            unsolvable_stopped += usize::from(full.plan.is_none() && outcome.plan.is_none());

            if let Some(plan) = outcome.plan {
                early_plans += 1;
                assert_eq!(plan.validate(&task), Ok(()), "seed {seed}");
                let cheapest = full.plan.as_ref().map(|plan| plan.cost);
                assert!(cheapest.is_some_and(|cost| cost <= plan.cost));
            }
        }
    }

    assert_ne!(early_plans, 0, "some searches stop with a plan in hand");
    assert_ne!(unsolvable_stopped, 0, "some unsolvable tasks are stopped");
}

/// Choosing a factoring gives up wherever the check says yes, and is
/// [`Factoring::auto`] otherwise.
#[test]
fn choosing_a_factoring_stops_at_any_point() {
    for seed in 0..40 {
        let task = random_task(seed, RandomTaskParams::default());
        let run = |limit| {
            let asked = Cell::new(0);
            let factoring = Factoring::auto_until(&task, || {
                asked.set(asked.get() + 1);
                asked.get() > limit
            });
            (factoring, asked.get())
        };

        let (full, questions) = run(usize::MAX);
        assert_eq!(full, Some(Factoring::auto(&task)), "seed {seed}");
        for limit in 0..questions {
            assert_eq!(run(limit).0, None, "seed {seed}, limit {limit}");
        }
    }
}
