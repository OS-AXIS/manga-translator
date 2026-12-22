"""Aspiration d'un chapitre : vrai navigateur, défilement complet, planches en pleine résolution."""
import base64
import re
from urllib.parse import urldefrag

from playwright.sync_api import Error as BrowserError
from playwright.sync_api import sync_playwright

MAX_PAGES = 400
BLOCKED = re.compile(r"just a moment|un instant|attention required|access denied|captcha|are you (a )?(human|robot)", re.I)

# Le lecteur est le groupe d'images de même emplacement (parent + grand-parent) qui couvre la plus grande surface :
# logos, bannières et vignettes « à lire aussi » n'en font pas partie.
FIND_PAGES = """() => {
  const place = e => e ? e.tagName + '.' + (e.classList[0] || '').replace(/\\d+/g, '') : '';
  const groups = {};
  for (const img of document.images) {
    if (img.naturalWidth < 300 || img.naturalHeight < 200) continue;
    const key = place(img.parentElement) + '>' + place(img.parentElement?.parentElement);
    const group = groups[key] ||= { area: 0, urls: [] };
    group.area += img.naturalWidth * img.naturalHeight;
    group.urls.push(img.currentSrc);
  }
  return Object.values(groups).sort((a, b) => b.area - a.area)[0]?.urls || [];
}"""

# Ce qui bouge pendant le défilement, y compris dans un lecteur à ascenseur interne.
POSITION = """() => [document.images.length, [...document.images].filter(i => i.complete).length,
  ...[...document.images].slice(-1).map(i => Math.round(i.getBoundingClientRect().top)), Math.round(scrollY)].join()"""

# Sous une fenêtre de consentement (cookies, âge), la molette est sans effet : on fait défiler le lecteur lui-même.
PUSH = """() => {
  for (let e = document.images[document.images.length >> 1]; e; e = e.parentElement)
    e.scrollBy({ top: 1200, behavior: 'instant' });
}"""

READ_LOCAL = """async url => {
  const bytes = new Uint8Array(await (await fetch(url)).arrayBuffer());
  let text = '';
  for (let i = 0; i < bytes.length; i += 32768) text += String.fromCharCode(...bytes.subarray(i, i + 32768));
  return btoa(text);
}"""


class ScrapeError(Exception):
    """Message destiné à l'utilisateur."""


def scrape(url, report):
    """Images du chapitre (octets), dans l'ordre. `report(texte, fait, total)` suit l'avancement."""
    if not re.match(r"https?://", url):
        raise ScrapeError("L'adresse doit commencer par http:// ou https://")
    with sync_playwright() as p:
        browser = p.chromium.launch()
        try:
            # le navigateur sans écran s'annonce « HeadlessChrome », que beaucoup de sites rejettent d'office
            agent = browser.new_page().evaluate("navigator.userAgent").replace("Headless", "")
            page = browser.new_context(user_agent=agent, locale="fr-FR",
                                       viewport={"width": 1280, "height": 1600}).new_page()
            waiting = track(page)
            report("Ouverture du chapitre", 0, 0)
            answer = page.goto(url, wait_until="domcontentloaded", timeout=60_000)
            settle(page, waiting)
            urls = collect(page, waiting, report)
            if not urls:
                status = answer.status if answer else 0
                if status in (401, 403, 429, 503) or BLOCKED.search(page.title()):
                    raise ScrapeError(f"Ce site refuse les robots ou exige une connexion (code {status}). L'application "
                                      "ne force pas ces protections : enregistre les images puis dépose-les ici.")
                raise ScrapeError("Aucune planche trouvée sur cette page. Vérifie que l'adresse est celle du chapitre, "
                                  "ou dépose les images à la main.")
            images = []
            for source in urls:
                images.append(download(page, source))
                report("Téléchargement des planches", len(images), len(urls))
            return images
        except BrowserError as error:
            raise ScrapeError(f"La page n'a pas pu être lue : {error.message.splitlines()[0]}") from error
        finally:
            browser.close()


def track(page):
    """Pages et images demandées au site et pas encore reçues : un site lent n'est pas un chapitre terminé."""
    waiting = set()
    page.on("request", lambda r: waiting.add(r) if r.resource_type in ("document", "image") else None)
    page.on("requestfinished", waiting.discard)
    page.on("requestfailed", waiting.discard)
    return waiting


def settle(page, waiting):
    calm = 0
    for _ in range(100):  # 20 s au plus
        page.wait_for_timeout(200)
        calm = 0 if waiting else calm + 1
        if calm == 4:
            break
    try:
        page.wait_for_load_state("networkidle", timeout=8_000)
    except BrowserError:
        pass  # publicités et statistiques empêchent souvent le réseau de se taire


def collect(page, waiting, report):
    """Adresses des planches : défile jusqu'en bas, puis tourne les pages si le lecteur n'en montre que quelques-unes."""
    scroll(page, waiting, report)
    urls = list(dict.fromkeys(page.evaluate(FIND_PAGES)))
    if len(urls) > 3:
        return urls
    start = page.url
    for key in ("ArrowRight", "ArrowLeft"):  # un lecteur de manga avance souvent vers la gauche
        idle = 0
        while idle < 2 and len(urls) < MAX_PAGES:
            page.keyboard.press(key)
            settle(page, waiting)
            if left_chapter(start, page.url):
                page.goto(start, wait_until="domcontentloaded")
                break
            new = [u for u in page.evaluate(FIND_PAGES) if u not in urls]
            idle = 0 if new else idle + 1
            urls += new
            report("Lecture page par page", len(urls), 0)
    return urls


def left_chapter(start, now):
    """Vrai si l'adresse n'est plus celle du chapitre de départ, éventuellement suivie d'un numéro de page."""
    root = re.sub(r"([/?&](p|page)?[=/]?0*1)?(\.html?)?/?$", "", urldefrag(start)[0])
    return not urldefrag(now)[0].startswith(root)


def scroll(page, waiting, report):
    """Descend d'un écran à la fois pour déclencher le chargement différé, jusqu'à ce que plus rien ne bouge."""
    page.mouse.move(640, 800)
    still, last = 0, None
    for _ in range(1500):
        page.mouse.wheel(0, 1200)
        page.wait_for_timeout(200)
        now = page.evaluate(POSITION)
        still = still + 1 if now == last else 0
        last = now
        if still >= (100 if waiting else 8):
            break
        if still:
            page.evaluate(PUSH)
        report("Défilement du chapitre", 0, 0)


def download(page, url):
    """Fichier d'origine, demandé comme le ferait la page (même session, même Referer)."""
    if not url.startswith("http"):  # blob: ou data: n'existent que dans la page
        return base64.b64decode(page.evaluate(READ_LOCAL, url))
    answer = page.context.request.get(url, headers={"Referer": page.url})
    if not answer.ok:
        raise ScrapeError(f"Le site refuse de livrer une planche (code {answer.status}). Dépose les images à la main.")
    return answer.body()
