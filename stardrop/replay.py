"""Play your test games and write the submission file; score files.

    from stardrop.replay import make_submission
    make_submission(model, STUDENT_ID, COURSE_CODE, path="submission.csv")

    python -m stardrop.replay score submission.csv --course-code FINAL-2026

Game g (0..99) of a student uses the seed student_seed(id, course) + g,
which fixes every tile of the game. The file holds the columns the agent
chose, space-separated. The grader replays them on the same tiles and adds
up the points itself; a game stops counting at its end, at the first token
that is not a legal column, or when the tokens run out.

The rules of the exam allow a *learned* agent only: make_submission plays
an SB3 model with its most likely legal action, one forward pass per move.
"""
import argparse
import csv
import hashlib
import sys

import numpy as np

from . import engine as E

GAMES = 100


class ParticipantVisibleError(Exception):
    pass


def norm_id(student_id):
    s = str(student_id).strip().upper()
    return str(int(s)) if s.isdigit() else s


def student_seed(student_id, course_code):
    """First game seed of a student. Game g uses student_seed + g."""
    text = f"{course_code}:{norm_id(student_id)}"
    return int.from_bytes(hashlib.sha256(text.encode()).digest()[:6], "big")


def model_policy(model):
    """Most likely legal action of an SB3 MaskablePPO model, for a Batch."""
    def act(batch):
        a, _ = model.predict(batch.obs(), action_masks=batch.masks(),
                             deterministic=True)
        return a
    return act


def as_policy(agent):
    """An SB3 model, or a function batch -> one column per game."""
    return model_policy(agent) if hasattr(agent, "predict") else agent


def play(model, seeds):
    """Play the games `seeds`. Returns (columns chosen per game, scores)."""
    policy = as_policy(model)
    b = E.Batch(len(seeds))
    for i, s in enumerate(seeds):
        b.reset(i, int(s))
    log = [[] for _ in seeds]
    while not b.done.all():
        a = np.asarray(policy(b), np.int64)
        for i in np.flatnonzero(~b.done):
            log[i].append(str(int(a[i])))
        b.step(a)
    return [" ".join(l) for l in log], b.score.astype(float)


PRACTICE_SEEDS = np.arange(10_000, 10_200)   # never test or training games


def evaluate(agent, seeds=PRACTICE_SEEDS):
    """Scores of `agent` (SB3 model or function) on the practice games."""
    return play(agent, seeds)[1]


def _tokens(text):
    out = []
    for t in (text if isinstance(text, str) else "").split():
        if not t.isdigit():
            break
        out.append(int(t))
    return out


def replay(seeds, texts):
    """Scores of the games `seeds` replayed from the strings `texts`."""
    acts = [_tokens(t) for t in texts]
    b = E.Batch(len(seeds))
    for i, s in enumerate(seeds):
        b.reset(i, int(s))
    a = np.full(len(seeds), -1, np.int64)
    t = 0
    while not b.done.all():
        for i in range(len(seeds)):
            a[i] = acts[i][t] if t < len(acts[i]) else -1   # -1 ends the game
        b.step(a)
        t += 1
    return b.score.astype(float)


def score_file(path, course_code, roster=None, games=GAMES):
    """Replay a submission file. Returns (student id, score per game)."""
    csv.field_size_limit(sys.maxsize)
    with open(path, newline="") as fh:
        rows = list(csv.DictReader(fh))
    ids = {norm_id(r["student_id"]) for r in rows}
    if len(ids) != 1:
        raise ParticipantVisibleError("every row must carry the same student_id")
    student = ids.pop()
    if roster is not None and student not in {norm_id(s) for s in roster}:
        raise ParticipantVisibleError(f"student_id '{student}' is not on the class list")
    played = {}
    for r in rows:
        gid = int(r["game_id"])
        if gid in played:
            raise ParticipantVisibleError(f"game_id {gid} appears twice")
        played[gid] = r["commands"]
    base = student_seed(student, course_code)
    return student, replay([base + g for g in range(games)],
                           [played.get(g, "") for g in range(games)])


def make_submission(model, student_id, course_code, path="submission.csv",
                    games=GAMES):
    """Play your 100 test games with `model`, write the submission file and
    return the score the grader will compute from it."""
    seeds = student_seed(student_id, course_code) + np.arange(games)
    columns, scores = play(model, seeds)
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["game_id", "student_id", "commands"])
        for g, text in enumerate(columns):
            w.writerow([g, student_id, text])
    _, check = score_file(path, course_code, games=games)
    assert np.array_equal(check, scores), "replay disagrees with the games played"
    print(f"{path}: {games} games for student {student_id}, "
          f"mean score {scores.mean():.1f} (median {np.median(scores):.0f})")
    return float(scores.mean())


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="what", required=True)
    sc = sub.add_parser("score", help="replay submission files and print scores")
    sc.add_argument("files", nargs="+")
    sc.add_argument("--course-code", required=True)
    sc.add_argument("--roster", help="text file with one valid student id per line")
    a = ap.parse_args()
    roster = None
    if a.roster:
        roster = [l.strip() for l in open(a.roster) if l.strip()]
    for path in a.files:
        try:
            student, s = score_file(path, a.course_code, roster)
            print(f"{path}\t{student}\tmean {s.mean():.1f}\tmedian "
                  f"{np.median(s):.0f}\tmin {s.min():.0f}\tmax {s.max():.0f}")
        except (ParticipantVisibleError, KeyError, ValueError) as e:
            print(f"{path}\tREJECTED: {e}")


if __name__ == "__main__":
    main()
