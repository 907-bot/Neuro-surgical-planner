import asyncio
import os
import sys
from pathlib import Path

OUTPUT_DIR = Path(__file__).parent.parent / "outputs" / "screenshots"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

async def capture_clinical_dashboard():
    from playwright.async_api import async_playwright

    async with async_playwright() as p:
        browser = await p.chromium.launch(headless=True)
        context = await browser.new_context(
            viewport={"width": 1400, "height": 1050},
            device_scale_factor=2,  # Retina quality
        )
        page = await context.new_page()

        # Try port 8501 (host) first, then 8502 (docker)
        url = "http://localhost:8501"
        print(f"Connecting to {url}...")
        try:
            await page.goto(url, wait_until="networkidle", timeout=15000)
        except Exception as e:
            print(f"Failed to connect to 8501: {e}. Trying 8502...")
            url = "http://localhost:8502"
            await page.goto(url, wait_until="networkidle", timeout=15000)

        # Wait for Streamlit app to load
        print("Waiting for page load...")
        await page.wait_for_timeout(5000)

        # Let's take an initial full-page screenshot of the dashboard before generation
        initial_path = str(OUTPUT_DIR / "dashboard_initial.png")
        await page.screenshot(path=initial_path, full_page=True)
        print(f"📸 Captured initial dashboard: {initial_path}")

        # Locate the "Generate Top 5 Plans" button and click it
        print("Locating plan generation button...")
        gen_button = page.locator('button:has-text("Generate Top 5 Plans")')
        if await gen_button.count() > 0:
            print("Clicking 'Generate Top 5 Plans' button...")
            await gen_button.first.click()
            # Wait for calculation to complete (Monte Carlo runs counterfactuals)
            print("Waiting 12 seconds for causal simulations to complete...")
            await page.wait_for_timeout(12000)
        else:
            print("⚠️ 'Generate Top 5 Plans' button not found! Maybe already run or layout different.")

        # Take full page screenshot of the populated dashboard
        full_path = str(OUTPUT_DIR / "clinical_dashboard_full.png")
        await page.screenshot(path=full_path, full_page=True)
        print(f"📸 Captured full clinical dashboard: {full_path}")

        # Let's capture individual components by scrolling to them
        sections = [
            ("Patient Overview & Corridor Planner", "Surgical Corridor Planner", "corridor_planner"),
            ("Top 5 Surgical Plans", "Top 5 Surgical Plans", "top_5_plans"),
            ("Why This Plan? (Causal Explainability)", "Why This Plan?", "causal_explainability"),
            ("Risk Dashboard Gauges", "Risk Dashboard", "risk_dashboard"),
            ("Outcome Simulator", "Outcome Simulator", "outcome_simulator"),
            ("Anatomical Risk Heatmap", "Anatomical Risk Heatmap", "anatomical_heatmap"),
            ("Procedure Timeline", "Procedure Timeline", "procedure_timeline")
        ]

        for section_title, search_text, filename in sections:
            print(f"Locating section: {section_title}...")
            header = page.get_by_text(search_text)
            if await header.count() > 0:
                await header.first.scroll_into_view_if_needed()
                await page.wait_for_timeout(1500)

                # Get bounding box of header to adjust scroll position nicely
                box = await header.first.bounding_box()
                if box:
                    # Scroll slightly above the header to capture header + content
                    scroll_y = max(0, box["y"] - 40)
                    await page.evaluate(f"window.scrollTo(0, {scroll_y})")
                    await page.wait_for_timeout(1000)

                    # Capture the current viewport
                    view_path = str(OUTPUT_DIR / f"section_{filename}.png")
                    await page.screenshot(path=view_path)
                    print(f"✅ Captured {section_title}: {view_path}")
                else:
                    print(f"⚠️ Could not get bounding box for {section_title}")
            else:
                print(f"⚠️ Header for '{section_title}' (text: '{search_text}') not found!")

        await browser.close()
        print("\nScreenshot process complete.")

if __name__ == "__main__":
    asyncio.run(capture_clinical_dashboard())
