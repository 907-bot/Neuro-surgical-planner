"""
scripts/screenshot_corridor_planner.py
Take a Playwright screenshot of the Surgical Corridor Planner section.
"""

import asyncio
import os
from pathlib import Path

OUTPUT_DIR = Path(__file__).parent.parent / "outputs" / "screenshots"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


async def take_screenshots():
    from playwright.async_api import async_playwright

    async with async_playwright() as p:
        browser = await p.chromium.launch(headless=True)
        context = await browser.new_context(
            viewport={"width": 1600, "height": 900},
            device_scale_factor=2,  # retina quality
        )
        page = await context.new_page()

        print("Opening dashboard...")
        await page.goto("http://localhost:8502", wait_until="networkidle", timeout=30000)

        # Wait for Streamlit to finish loading
        await page.wait_for_timeout(4000)

        # Full page screenshot first
        full_path = str(OUTPUT_DIR / "dashboard_full.png")
        await page.screenshot(path=full_path, full_page=True)
        print(f"✅ Full page: {full_path}")

        # Scroll to and screenshot the Surgical Corridor Planner section
        # Find the subheader "🔬 Surgical Corridor Planner"
        corridor_header = page.get_by_text("Surgical Corridor Planner")
        if await corridor_header.count() > 0:
            await corridor_header.first.scroll_into_view_if_needed()
            await page.wait_for_timeout(1500)

            # Get the bounding box of the section to crop
            header_box = await corridor_header.first.bounding_box()
            if header_box:
                # Screenshot the viewport at that scroll position
                scroll_y = header_box["y"] - 60
                await page.evaluate(f"window.scrollTo(0, {max(0, scroll_y)})")
                await page.wait_for_timeout(1000)

                corridor_path = str(OUTPUT_DIR / "corridor_planner_viewport.png")
                await page.screenshot(path=corridor_path)
                print(f"✅ Corridor planner viewport: {corridor_path}")

                # Also clip just the corridor section (tall crop)
                clip_path = str(OUTPUT_DIR / "corridor_planner_section.png")
                await page.screenshot(
                    path=clip_path,
                    clip={
                        "x": 0,
                        "y": max(0, header_box["y"] - 20),
                        "width": 1600,
                        "height": min(1200, page.viewport_size["height"]),
                    }
                )
                print(f"✅ Corridor planner clipped: {clip_path}")
            else:
                print("⚠ Could not get bounding box for corridor header")
        else:
            print("⚠ Corridor Planner section not found on page — taking scroll screenshots")
            # Take screenshots at multiple scroll positions
            for i, scroll_y in enumerate([0, 800, 1600, 2400, 3200]):
                await page.evaluate(f"window.scrollTo(0, {scroll_y})")
                await page.wait_for_timeout(800)
                snap_path = str(OUTPUT_DIR / f"dashboard_scroll_{scroll_y}.png")
                await page.screenshot(path=snap_path)
                print(f"✅ Scroll {scroll_y}px: {snap_path}")

        await browser.close()
        print(f"\nAll screenshots saved to: {OUTPUT_DIR}")


if __name__ == "__main__":
    asyncio.run(take_screenshots())
