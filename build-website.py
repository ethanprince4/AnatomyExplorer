"""Build the existing Specimen design for Cloudflare; no third-party packages."""
import argparse
import functools
import http.server
import importlib.util
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DESIGN = ROOT / "docs/design/2026-10-14-layered-human"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--serve", action="store_true")
    parser.add_argument("--draft", action="store_true", help="Build an unindexed review site into dist-preview")
    parser.add_argument("--port", type=int, default=8788)
    args = parser.parse_args()
    OUT = ROOT / ("dist-preview" if args.draft else "dist")
    # The original builder replaces an earlier generated directory. Only allow
    # our literal workspace/dist, and reject links before passing it to that code.
    if OUT.is_symlink() or OUT.resolve() != ROOT / OUT.name:
        parser.error("dist must be a real directory inside this website workspace")
    if OUT.exists() and any(p.is_symlink() or p.is_junction() for p in OUT.rglob("*")):
        parser.error("dist contains a filesystem link; choose a clean build directory")
    spec = importlib.util.spec_from_file_location("specimen_build", DESIGN / "site/build.py")
    builder = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(builder)
    builder.build(OUT, "/", wipe=False)
    # Keep older shared links' cached image address working as the artwork changes.
    for legacy_image in ("og-card.jpg", "layered-human-models-20261021.jpg"):
        shutil.copyfile(OUT / "img/layered-human-preview-20261021.jpg", OUT / "img" / legacy_image)
    # A distinct share address lets Messages fetch a new card without resolving
    # a query-string test back to the homepage's existing Open Graph identity.
    share = OUT / "share"
    share.mkdir(exist_ok=True)
    share_html = (OUT / "index.html").read_text(encoding="utf-8")
    share_html = share_html.replace("<head>", '<head>\n<base href="/">', 1)
    share_html = share_html.replace(
        '<meta property="og:url" content="https://layeredhuman.com/">',
        '<meta property="og:url" content="https://layeredhuman.com/share/">',
        1,
    )
    (share / "index.html").write_text(share_html, encoding="utf-8")
    # Preserve the source credit records alongside the public images.
    for rel in ("assets/images/CREDITS.json", "assets/images/rad/CREDITS.json"):
        source = DESIGN / rel
        target = OUT / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(source.read_bytes())
    provenance = DESIGN / "site/specimen/img/current/PROVENANCE.json"
    (OUT / "img/current/PROVENANCE.json").write_bytes(provenance.read_bytes())
    # Demo frame and contour paths are read from JSON, not literal HTML links.
    interactive = DESIGN / "site/specimen/img/interactive"
    if interactive.exists():
        shutil.copytree(interactive, OUT / "img/interactive", dirs_exist_ok=True)
    for source in (DESIGN / "assets/fonts").glob("OFL-*.txt"):
        (OUT / "assets/fonts" / source.name).write_bytes(source.read_bytes())
    (OUT / "_headers").write_text(
        "/*\n"
        "  X-Content-Type-Options: nosniff\n"
        "  Referrer-Policy: strict-origin-when-cross-origin\n"
        + ("  X-Robots-Tag: noindex, nofollow, noarchive\n" if args.draft else ""),
        encoding="utf-8",
    )
    if args.draft:
        (OUT / "robots.txt").write_text("User-agent: *\nDisallow: /\n", encoding="utf-8")
        for page in OUT.rglob("*.html"):
            html = page.read_text(encoding="utf-8")
            html = html.replace("<head>", '<head>\n<meta name="robots" content="noindex, nofollow, noarchive">', 1)
            page.write_text(html, encoding="utf-8")
    files = [p for p in OUT.rglob("*") if p.is_file()]
    oversized = [str(p.relative_to(OUT)) for p in files if p.stat().st_size > 25 * 1024 * 1024]
    if oversized or len(files) > 20000:
        parser.error(f"Build exceeds static hosting limits: {len(files)} files; oversized: {oversized}")
    print(f"Cloudflare output: {len(files)} files, {sum(p.stat().st_size for p in files) / 1e6:.1f} MB")
    if args.serve:
        handler = functools.partial(builder.Host, directory=str(OUT))
        with http.server.ThreadingHTTPServer(("127.0.0.1", args.port), handler) as server:
            print(f"Preview: http://127.0.0.1:{args.port}/ (Ctrl+C stops)", flush=True)
            try:
                server.serve_forever()
            except KeyboardInterrupt:
                pass


if __name__ == "__main__":
    main()
