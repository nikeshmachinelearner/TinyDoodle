from src.v06.scene_planner import (
    plan_scene,
    detect_action,
    detect_character_count,
)


def test_character_count():
    assert detect_character_count(
        "Three people are walking"
    ) == 3

    assert detect_character_count(
        "Two characters are running"
    ) == 2


def test_actions():
    assert detect_action(
        "Someone is walking"
    ) == "walk"

    assert detect_action(
        "A person is looking around"
    ) == "look_around"

    assert detect_action(
        "A person is jumping"
    ) == "jump"


def test_scene():
    scene = plan_scene(
        "Three people are walking in a forest"
    )

    assert scene["background"] == "forest"
    assert len(scene["characters"]) == 3

    print("TinyDoodle V0.6 tests passed!")


if __name__ == "__main__":
    test_character_count()
    test_actions()
    test_scene()