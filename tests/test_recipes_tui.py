"""Drive the recipes dialog through the real TUI against a fake backend."""
import asyncio

from textual.widgets import Input, ListView

from tests.conftest import FakeClient
from tui.recipes import RecipeStore
from tui.screens import RecipesScreen


def run(coro):
    return asyncio.run(coro)


def test_save_apply_and_send(state_dir):
    from tui.app import SteeringApp

    async def scenario():
        app = SteeringApp()
        async with app.run_test(size=(160, 48)) as pilot:
            await pilot.pause(0.2)
            assert set(app.vectors) == {"happy", "pirate", "poetic", "formal"}

            # Dial in a mix and save it from the dialog.
            app._apply_steering_state([
                {"name": "pirate", "magnitude": 4.0},
                {"name": "poetic", "magnitude": 1.5},
            ])
            await pilot.press("ctrl+o")
            await pilot.pause(0.1)
            assert isinstance(app.screen, RecipesScreen)
            app.screen.query_one("#recipe-name", Input).value = "sea shanty"
            await pilot.click("#recipe-save")
            await pilot.pause(0.1)
            # Import a pasted share line too.
            app.screen.query_one("#recipe-name", Input).value = "tetraslam: happy +3, poetic +2, formal -2"
            await pilot.click("#recipe-save")
            await pilot.pause(0.1)
            assert [r.name for r in app.recipes.all()] == ["sea shanty", "tetraslam"]
            await pilot.press("escape")
            await pilot.pause(0.05)

            # Zero everything, then apply 'tetraslam' via the list.
            app._apply_steering_state([])
            await pilot.press("ctrl+o")
            await pilot.pause(0.1)
            listv = app.screen.query_one("#recipe-list", ListView)
            listv.focus()
            listv.index = 1
            await pilot.press("enter")
            await pilot.pause(0.1)
            assert not isinstance(app.screen, RecipesScreen)
            assert app._current_steering_payload() == [
                {"name": "happy", "magnitude": 3.0},
                {"name": "poetic", "magnitude": 2.0},
                {"name": "formal", "magnitude": -2.0},
            ]
            # Session snapshot updated, and the dial widgets moved.
            assert app.current_session.steering == app._current_steering_payload()
            row_val = app.query_one("#mag-formal", Input).value
            assert row_val == "-2.00"

            # The next request goes out with the recipe's mix.
            app.query_one("#user-input", Input).value = "good morning"
            app._send_current_input()
            await pilot.pause(0.3)
            assert FakeClient.requests[-1] == app._current_steering_payload()
            msgs = app.history.messages_for(app.current_session.id)
            assert msgs[-1].role == "assistant"
            assert msgs[-1].steering == FakeClient.requests[-1]

        # Saved to disk.
        assert [r.name for r in RecipeStore(state_dir / "recipes.json").all()] == ["sea shanty", "tetraslam"]

    run(scenario())


def test_recipe_with_missing_vector_applies_the_rest(state_dir):
    RecipeStore(state_dir / "recipes.json").save(
        "ghost", [{"name": "chuunibyo", "magnitude": 5.0}, {"name": "happy", "magnitude": 2.0}]
    )
    from tui.app import SteeringApp

    async def scenario():
        app = SteeringApp()
        async with app.run_test(size=(160, 48)) as pilot:
            await pilot.pause(0.2)
            app._apply_steering_state([{"name": "pirate", "magnitude": 7.0}])
            app.apply_recipe(app.recipes.get("ghost"))
            await pilot.pause(0.05)
            # Recipes replace the whole mix: pirate goes to zero, chuunibyo is skipped.
            assert app._current_steering_payload() == [{"name": "happy", "magnitude": 2.0}]

    run(scenario())


def test_delete_from_dialog(state_dir):
    store = RecipeStore(state_dir / "recipes.json")
    store.save("a", [{"name": "happy", "magnitude": 1.0}])
    store.save("b", [{"name": "pirate", "magnitude": 1.0}])
    from tui.app import SteeringApp

    async def scenario():
        app = SteeringApp()
        async with app.run_test(size=(160, 48)) as pilot:
            await pilot.pause(0.2)
            await pilot.click("#btn-recipes")
            await pilot.pause(0.1)
            assert isinstance(app.screen, RecipesScreen)
            await pilot.click("#recipe-delete")
            await pilot.pause(0.1)
            assert [r.name for r in app.recipes.all()] == ["b"]
            await pilot.click("#recipe-copy")
            await pilot.pause(0.05)
            assert app.clipboard == "b: pirate +1"

    run(scenario())
