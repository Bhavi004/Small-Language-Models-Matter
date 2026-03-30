"""
BrowserSession — manages a Playwright CDP connection to Lightpanda.

Handles page navigation, text extraction, DuckDuckGo search,
stealth configuration, and CAPTCHA detection.
"""

from __future__ import annotations

import asyncio
import random
from urllib.parse import quote_plus

from slmm.constants import (
    LIGHTPANDA_CDP_URL,
    MAX_WEB_PAGES,
    WEB_CONNECT_TIMEOUT_MS,
    WEB_PAGE_TIMEOUT_MS,
    WEB_SEARCH_DELAY_SECONDS,
)

# ── Realistic User-Agent strings for rotation ──
_USER_AGENTS = [
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36",
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36",
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/18.2 Safari/605.1.15",
    "Mozilla/5.0 (X11; Linux x86_64; rv:133.0) Gecko/20100101 Firefox/133.0",
]

# ── Extra HTTP headers to appear legitimate ──
_EXTRA_HEADERS = {
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Accept-Language": "en-US,en;q=0.9",
    "Accept-Encoding": "gzip, deflate",
    "DNT": "1",
    "Sec-Fetch-Dest": "document",
    "Sec-Fetch-Mode": "navigate",
    "Sec-Fetch-Site": "none",
    "Sec-Fetch-User": "?1",
    "Upgrade-Insecure-Requests": "1",
}

# ── JS: Extract clean text from a web page ──
_EXTRACT_TEXT_JS = """
() => {
    const removeSelectors = 'nav, header, footer, aside, script, style, noscript, ' +
        '[role="banner"], [role="navigation"], [role="contentinfo"], ' +
        '.sidebar, .menu, .ad, .advertisement, .cookie-banner';

    let root = document.querySelector('article')
        || document.querySelector('main')
        || document.querySelector('[role="main"]')
        || document.querySelector('.content, .post, .entry, #content, #main');

    if (!root) root = document.body;
    if (!root) return { title: document.title || '', text: '' };

    const clone = root.cloneNode(true);
    clone.querySelectorAll(removeSelectors).forEach(el => el.remove());

    let text = clone.innerText || clone.textContent || '';
    text = text.replace(/\\n{3,}/g, '\\n\\n').trim();

    return { title: document.title || '', text };
}
"""

# ── JS: Extract links from a web page ──
_EXTRACT_LINKS_JS = """
() => {
    const seen = new Set();
    const links = [];
    for (const a of document.querySelectorAll('a[href]')) {
        let href = a.href;
        if (!href || !href.startsWith('http')) continue;
        // Strip fragment
        const idx = href.indexOf('#');
        if (idx !== -1) href = href.substring(0, idx);
        if (seen.has(href)) continue;
        seen.add(href);
        const text = (a.innerText || a.textContent || '').trim().substring(0, 100);
        if (text) links.push({ text, href });
        if (links.length >= 30) break;
    }
    return links;
}
"""

# ── JS: Extract DuckDuckGo search results ──
_EXTRACT_SEARCH_RESULTS_JS = """
() => {
    const results = [];
    let rank = 0;
    for (const el of document.querySelectorAll('#links .result, .result')) {
        rank++;
        const titleEl = el.querySelector('.result__a');
        const urlEl = el.querySelector('.result__url');
        const snippetEl = el.querySelector('.result__snippet');
        if (!titleEl) continue;

        let href = titleEl.getAttribute('href') || '';
        // DDG returns protocol-relative URLs or redirect URLs
        if (href.startsWith('//')) href = 'https:' + href;
        // Extract actual URL from DDG redirect: //duckduckgo.com/l/?uddg=ENCODED_URL
        if (href.includes('uddg=')) {
            try {
                const url = new URL(href);
                const actual = url.searchParams.get('uddg');
                if (actual) href = decodeURIComponent(actual);
            } catch(e) {}
        }

        results.push({
            rank,
            title: (titleEl.innerText || '').trim(),
            url: href,
            display_url: urlEl ? urlEl.innerText.trim() : '',
            snippet: snippetEl ? snippetEl.innerText.trim() : '',
        });
        if (results.length >= 10) break;
    }
    return results;
}
"""

# ── JS: Detect DuckDuckGo CAPTCHA ──
_DETECT_CAPTCHA_JS = """
() => {
    // If we have real results, no CAPTCHA
    if (document.querySelector('.result__a')) return false;
    // Check for CAPTCHA indicators
    const html = document.documentElement.innerHTML || '';
    if (html.includes('CAPTCHA') || html.includes('captcha')) return true;
    if (document.querySelector('iframe[src*="captcha"]')) return true;
    if (document.querySelector('div[class*="captcha"]')) return true;
    if (document.querySelector('script[src*="challenges.cloudflare.com"]')) return true;
    // If there are no results and page seems loaded, likely blocked
    return !document.querySelector('.result');
}
"""


class BrowserSession:
    """
    Manages a single Playwright CDP connection to Lightpanda.
    Provides navigation, search, and content extraction methods.
    """

    def __init__(
        self,
        ws_url: str = LIGHTPANDA_CDP_URL,
        page_timeout_ms: int = WEB_PAGE_TIMEOUT_MS,
        connect_timeout_ms: int = WEB_CONNECT_TIMEOUT_MS,
    ):
        self._ws_url = ws_url
        self._page_timeout_ms = page_timeout_ms
        self._connect_timeout_ms = connect_timeout_ms
        self._playwright = None
        self._browser = None
        self._context = None
        self._page = None
        self._history: list[str] = []
        self.visit_count = 0
        self.max_visits = MAX_WEB_PAGES

    async def connect(self):
        """Connect to Lightpanda via CDP. Apply stealth + realistic headers."""
        from playwright.async_api import async_playwright

        self._playwright = await async_playwright().start()

        try:
            self._browser = await self._playwright.chromium.connect_over_cdp(
                self._ws_url,
                timeout=self._connect_timeout_ms,
            )
        except Exception as e:
            await self._cleanup_playwright()
            raise ConnectionError(
                f"Cannot connect to Lightpanda at {self._ws_url}. "
                f"Ensure it is running:\n"
                f"  docker run -d --name lightpanda -p 9222:9222 lightpanda/browser:nightly\n"
                f"  OR: lightpanda serve --host 127.0.0.1 --port 9222\n"
                f"Error: {e}"
            ) from e

        # Lightpanda's CDP supports a subset of Chromium's protocol.
        # Avoid locale, timezone, viewport — they trigger UnknownMethod errors.
        # Use the default context from the CDP connection instead of new_context().
        contexts = self._browser.contexts
        if contexts:
            self._context = contexts[0]
        else:
            self._context = await self._browser.new_context()

        self._page = await self._context.new_page()
        self._page.set_default_timeout(self._page_timeout_ms)

        # Set User-Agent via extra HTTP headers on the page
        ua = random.choice(_USER_AGENTS)
        await self._page.set_extra_http_headers({**_EXTRA_HEADERS, "User-Agent": ua})

        # Apply stealth JS (patch navigator.webdriver, etc.)
        try:
            await self._page.add_init_script(
                "Object.defineProperty(navigator, 'webdriver', { get: () => undefined });\n"
                "Object.defineProperty(navigator, 'languages', { get: () => ['en-US', 'en'] });"
            )
        except Exception:
            pass  # Lightpanda may not support addInitScript — non-critical

    async def navigate(self, url: str) -> dict:
        """
        Navigate to a URL and extract page content.
        Returns: {title: str, text: str, links: list[{text, href}], url: str}
        """
        if not self._page:
            raise ConnectionError("Browser not connected. Call connect() first.")

        self.visit_count += 1

        try:
            response = await self._page.goto(url, wait_until="domcontentloaded")
        except Exception as e:
            err_msg = str(e)
            # Page might have redirected or timed out — return error, don't crash
            return {
                "title": "",
                "text": f"Failed to load {url}: {err_msg[:200]}",
                "links": [],
                "url": url,
                "error": True,
            }

        # Brief wait for JS rendering
        await self._page.wait_for_timeout(1000)

        status = response.status if response else 0
        if status >= 400:
            return {
                "title": "",
                "text": f"HTTP error {status} for {url}",
                "links": [],
                "url": url,
                "error": True,
            }

        # "Execution context destroyed" happens when the page redirects
        # during evaluate(). Retry once after a short wait.
        for attempt in range(2):
            try:
                data = await self._page.evaluate(_EXTRACT_TEXT_JS)
                links = await self._page.evaluate(_EXTRACT_LINKS_JS)
                break
            except Exception:
                if attempt == 0:
                    await self._page.wait_for_timeout(1500)
                else:
                    data = {"title": "", "text": ""}
                    links = []

        self._history.append(url)

        return {
            "title": data.get("title", ""),
            "text": data.get("text", ""),
            "links": links,
            "url": url,
        }

    async def search_ddg(self, query: str, max_results: int = 8) -> list[dict]:
        """
        Search DuckDuckGo via its HTML endpoint.
        Returns list of {rank, title, url, display_url, snippet}.
        """
        if not self._page:
            raise ConnectionError("Browser not connected. Call connect() first.")

        # Rate limit
        await asyncio.sleep(WEB_SEARCH_DELAY_SECONDS)

        encoded = quote_plus(query)
        search_url = f"https://html.duckduckgo.com/html/?q={encoded}"

        await self._page.goto(search_url, wait_until="domcontentloaded")
        await self._page.wait_for_timeout(1500)

        # Check for CAPTCHA
        is_captcha = await self._page.evaluate(_DETECT_CAPTCHA_JS)
        if is_captcha:
            # Retry once with a different User-Agent
            await self._rotate_user_agent()
            await self._page.goto(search_url, wait_until="domcontentloaded")
            await self._page.wait_for_timeout(1500)
            is_captcha = await self._page.evaluate(_DETECT_CAPTCHA_JS)
            if is_captcha:
                return [{"rank": 0, "title": "CAPTCHA", "url": "", "snippet": (
                    "DuckDuckGo returned a CAPTCHA challenge. "
                    "Search is temporarily blocked. Try again later or with a different query."
                ), "display_url": ""}]

        results = await self._page.evaluate(_EXTRACT_SEARCH_RESULTS_JS)

        self.visit_count += 1
        self._history.append(search_url)

        return results[:max_results]

    async def go_back(self) -> dict | None:
        """Navigate to the previous URL in history."""
        if len(self._history) < 2:
            return None

        # Remove current page from history
        self._history.pop()
        prev_url = self._history.pop()  # Will be re-added by navigate()
        return await self.navigate(prev_url)

    async def close(self):
        """Clean up all browser resources."""
        if self._page:
            try:
                await self._page.close()
            except Exception:
                pass
            self._page = None

        if self._context:
            try:
                await self._context.close()
            except Exception:
                pass
            self._context = None

        if self._browser:
            try:
                await self._browser.close()
            except Exception:
                pass
            self._browser = None

        await self._cleanup_playwright()

    async def _rotate_user_agent(self):
        """Switch to a different User-Agent via extra HTTP headers."""
        new_ua = random.choice(_USER_AGENTS)
        if self._page:
            await self._page.set_extra_http_headers({**_EXTRA_HEADERS, "User-Agent": new_ua})

    async def _cleanup_playwright(self):
        if self._playwright:
            try:
                await self._playwright.stop()
            except Exception:
                pass
            self._playwright = None
