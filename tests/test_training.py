"""Training pipeline smoke tests: tiny runs that exercise every file train.py writes."""

import json

import pytest

from quadruped import training
from quadruped.plotting import plot_training
from quadruped.runs import load_eval_history, load_scalars
from quadruped.training import TrainConfig, train

ENV = {"v_cmd": 0.5, "reset_noise": 0.1, "push_speed": 0.0}


@pytest.fixture
def runs_dir(tmp_path, monkeypatch):
    monkeypatch.setattr(training, "RUNS_DIR", tmp_path)
    monkeypatch.setattr(training, "CHECKPOINT_EVERY", 200)
    monkeypatch.setattr(training, "REFILL_STEPS", 100)
    monkeypatch.setattr(training, "FINAL_EVAL_EPISODES", 1)
    monkeypatch.setattr(training, "HELDOUT_EPISODES", 1)
    return tmp_path


def small_config(**overrides) -> TrainConfig:
    config = {
        "steps": 400,
        "env": dict(ENV),
        "run_name": "tiny",
        "eval_every": 200,
        "eval_episodes": 1,
        "hparams": {"learning_starts": 50, "batch_size": 32},
    }
    return TrainConfig(**{**config, **overrides})


def test_sac_run_writes_everything_and_resumes(runs_dir):
    run_dir = train(small_config())
    for name in ("config.json", "model.zip", "best_model.zip", "eval_history.json", "eval.json"):
        assert (run_dir / name).exists(), name
    assert (run_dir / "checkpoints" / "rl_model_400_steps.zip").exists()

    config = json.loads((run_dir / "config.json").read_text())
    assert config["env"] == ENV and config["algo"] == "sac" and config["n_envs"] == 1
    assert config["hparams"]["batch_size"] == 32 and "torch" in config["versions"]
    assert [h["steps"] for h in load_eval_history(run_dir)] == [200, 400]
    results = json.loads((run_dir / "eval.json").read_text())
    assert set(results) == {"zero", "random", "policy", "heldout"}
    assert results["zero"]["survived"] == 1  # the PD controller alone stands for 20 s

    with pytest.raises(FileExistsError):  # a second run can't silently overwrite the first
        train(small_config())
    with pytest.raises(ValueError):  # already at 400 steps
        train(TrainConfig(steps=400), resume=run_dir, final_eval=False)

    train(TrainConfig(steps=700), resume=run_dir, final_eval=False)
    config = json.loads((run_dir / "config.json").read_text())
    assert config["steps"] == 700 and config["resumed_from_steps"] == 400
    assert config["env"] == ENV and config["hparams"]["batch_size"] == 32  # settings are kept
    assert [h["steps"] for h in load_eval_history(run_dir)] == [200, 400, 600]

    assert "eval/return" in load_scalars(run_dir)
    assert plot_training([run_dir], runs_dir / "training.png").exists()
    assert plot_training([run_dir, run_dir], runs_dir / "cmp.png", x="minutes").exists()


def test_fine_tune_starts_from_another_run(runs_dir):
    source = train(small_config(steps=200, eval_every=0), final_eval=False)
    pushed = {**ENV, "push_speed": 1.1}
    tuned = train(
        small_config(run_name="tuned", env=pushed, init_from=str(source), hparams={}, steps=300),
        final_eval=False,
    )
    config = json.loads((tuned / "config.json").read_text())
    assert config["init_from"] == str(source) and config["env"]["push_speed"] == 1.1
    assert (tuned / "model.zip").exists()


def test_ppo_run(runs_dir):
    config = small_config(
        algo="ppo",
        run_name="ppo",
        steps=256,
        n_envs=2,
        vec_env="dummy",
        eval_every=0,
        hparams={"n_steps": 64, "batch_size": 32},
    )
    run_dir = train(config, final_eval=False)
    assert json.loads((run_dir / "config.json").read_text())["n_envs"] == 2
    assert (run_dir / "model.zip").exists()


def test_fine_tune_into_a_wider_observation_starts_from_the_same_policy(runs_dir):
    """Turning on heading_hold adds an input; the grown policy must act like the source at first."""
    import numpy as np
    from stable_baselines3 import SAC

    from quadruped.env import A1Env
    from quadruped.training import grow_observation

    source_dir = train(small_config(steps=200, eval_every=0), final_eval=False)
    source = SAC.load(source_dir / "model.zip", device="cpu")
    env = A1Env(heading_hold=True, **ENV)
    grown = SAC("MlpPolicy", env, device="cpu")
    grow_observation(source, grown)

    obs, _ = env.reset(seed=0)
    wide = np.tile(obs, (3, 1))
    wide[:, -1] = [-1.0, 0.0, 2.0]  # the new input has zero weight: it can't matter yet
    actions = grown.predict(wide, deterministic=True)[0]
    assert np.allclose(actions, source.predict(obs[:46], deterministic=True)[0], atol=1e-6)
    assert grown.log_ent_coef.item() == pytest.approx(source.log_ent_coef.item())
    env.close()

    heading_env = {**ENV, "heading_hold": True}
    tuned = train(
        small_config(run_name="heading", env=heading_env, init_from=str(source_dir), hparams={}),
        final_eval=False,
    )
    assert SAC.load(tuned / "model.zip", device="cpu").observation_space.shape == (47,)
