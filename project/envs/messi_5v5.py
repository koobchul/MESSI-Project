import jax

from footballworld import (
    FootballWorld,
    MatchConfig,
    Player,
    PlayerProfile,
)


def make_player(
    player_id,
    x,
    y,
    goalkeeper=False,
):
    return Player(
        profile=PlayerProfile(
            player_id=player_id,
            is_goalkeeper=goalkeeper,
        ),
        initial_position=(
            x,
            y,
        ),
    )


DEFAULT_FORMATION_5V5 = "2-2"
# Team-relative positions in metres, ordered GK and outfield lines from back to front.
# These are authored starting positions for the project.
FORMATIONS_5V5 = {
    "2-2": ((-50., 0.), (-30., -15.), (-30., 15.), (-10., -8.), (-10., 8.)),
    "2-1-1": ((-50., 0.), (-30., -15.), (-30., 15.), (-21., 0.), (-9., 0.)),
}


def make_5v5_rosters(*, formation=DEFAULT_FORMATION_5V5):
    """Create two matching rosters in their respective attacking frames."""
    if formation not in FORMATIONS_5V5:
        raise ValueError(f"unknown 5v5 formation: {formation}")
    positions = FORMATIONS_5V5[formation]
    return tuple(
        tuple(make_player(base + index, x, y, goalkeeper=index == 0)
              for index, (x, y) in enumerate(positions))
        for base in (1, 101)
    )


def make_5v5_env(
    seed=0,
    *,
    formation=DEFAULT_FORMATION_5V5,
):
    """
    Create the default project 5v5 environment and initial reset.

    This keeps the original public interface unchanged:

        env, reset = make_5v5_env(seed=0)
    """

    home, away = make_5v5_rosters(formation=formation)

    env = FootballWorld(
        match=MatchConfig(
            minimum_team_players=(
                5,
                5,
            )
        )
    )

    reset = env.reset(
        home,
        away,
        key=jax.random.key(seed),
    )

    return (
        env,
        reset,
    )


def reset_5v5_env(
    env,
    seed,
    *,
    formation=DEFAULT_FORMATION_5V5,
):
    """
    Reset an EXISTING 5v5 FootballWorld instance.

    This is used by the training loop when one match ends and
    another match begins.

    Important
    ---------
    The environment object itself is reused.

    Therefore the JIT rollout collector can continue using the
    same static environment configuration instead of constructing
    a new FootballWorld for every episode.
    """

    home, away = make_5v5_rosters(formation=formation)

    return env.reset(
        home,
        away,
        key=jax.random.key(seed),
    )
