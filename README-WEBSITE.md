# Layered Human website

The public atlas at [layeredhuman.com](https://layeredhuman.com/) uses the Specimen design. The home dissection leads into the body atlas, model browser, film room, histology slides, lessons, four study guides, release notes and installation help.

## Preview and publish

Use Python 3.12 or newer. Run `python build-website.py --serve` and open `http://127.0.0.1:8788/`. The build checks asset references and writes the static site into `dist/`. `python build-website.py --draft` creates a separate `dist-preview/` with indexing disabled.

For a production deployment use `npm ci` and `npm run deploy` with an authorized Cloudflare session. The `layeredhuman` Worker serves `dist/` at `layeredhuman.com` and `www.layeredhuman.com`. The separate `downloads.layeredhuman.com` origin serves installer content and application updates.

## Update the site

The shared home page, navigation, wall colours, guides and room content live under `docs/design/2026-10-14-layered-human/site/specimen/`. Put a room’s article, stylesheet, optional script and images in its folder under `rooms/`. Keep image source and licence information with the material. Check both phone and desktop layouts, the saved colour scheme, the study controls and the links between rooms before publishing.

Keep the [download page](https://layeredhuman.com/download/), release notes and software version on the home page in sync with the stable desktop release. Installation size is not the same as transfer size or free space required. Older installations need the one-time 4.0.12 update before checking the current Cloudflare channel.
