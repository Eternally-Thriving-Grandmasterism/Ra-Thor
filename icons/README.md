# Ra-Thor Visual Identity Assets

**Warm classic gold + circuit language**  
Prepared under PATSAGi Councils + TOLC 8  
Sole stewardship: Sherif (AlphaProMega) Botros · info@Rathor.ai

---

## Current Identity Set (v14.15.5+)

| File | Size | Purpose |
|------|------|---------|
| `ra-thor-icon-1024.png` | 1024×1024 | Master app icon / adaptive icon |
| `ra-thor-icon-512.png` | 512×512 | PWA / high-res |
| `ra-thor-icon-192.png` | 192×192 | Favicon / apple-touch-icon / PWA |
| `ra-thor-splash-1440x3200.png` | 1440×3200 | Launch / splash screen (remade Dec 16 2026 as a 2D painted A10-style master: the 3D model (take 427) is used only as the canon, proportion and pose reference, never as the final figure; RATHOR.AI™ wordmark; painted at 720×1280 and Lanczos-upscaled 2× (placed in a 1440×3200 canvas) for the 1440×3200 master; no live page references it) |
| `rathorai-og-canon34-safe-1200x630.png` | 1200×630 | Open Graph + X Card social preview, live. Safe-area reframe of the canon34 card (OG-SAFE-AREA-1, 2026-12-15): the same approved Master A10 figure (resized + 48 px edge blend), RATHOR.AI™ wordmark and tagline, moved inside a centred safe area so a ~1.5:1 comment-card crop keeps the whole wordmark and a centre square crop keeps the whole figure. Built by `scripts/og-safe-area/build_og_safe.py`. |
| `rathorai-og-canon34-1200x630.png` | 1200×630 | Open Graph + X Card social preview (Canon v3.4 Master A10 figure, RATHOR.AI™ wordmark, "Source Light, Mercy Thunder, Ethical Creative Intelligence."; CANON-V34-OG-CARD-1, 2026-12-12); kept on disk, no longer referenced |
| `rathorai-og-1200x630.png` | 1200×630 | Open Graph + X Card social preview (RATHOR.AI™ wordmark, bolt and meaning line; RATHORAI-OG-1, 2026-12-07); kept on disk, no longer referenced |
| `ra-thor-og-1200x630.png` | 1200×630 | Alternate social preview (remade Dec 16 2026 as a 2D painted A10-style master: the 3D model (take 427) is used only as the canon, proportion and pose reference, never as the final figure; RATHOR.AI™ wordmark in x 155-490; whole figure inside the centre square x 285-915; no live page references it, the live pages use `rathorai-og-canon34-safe-1200x630.png`) |

### Legacy (kept for compatibility)

| File | Purpose |
|------|---------|
| `thunder-favicon-192.jpg` | Previous favicon |
| `thunder-favicon-512.jpg` | Previous high-res |

---

## Design Language

- **Metal:** Warm classic gold (not neon, not cold yellow)
- **Motif:** Lightning bolt with integrated circuit traces
- **Background:** Deep charcoal / near-black with soft depth
- **Tone:** Premium, sovereign, eternal — never gimmicky

---

## Wiring

### manifest.json
Points to `ra-thor-icon-192.png`, `ra-thor-icon-512.png`, `ra-thor-icon-1024.png`.

### HTML `<head>` (index.html, chat.html, etc.)

```html
<link rel="icon" href="/icons/ra-thor-icon-192.png" type="image/png">
<link rel="apple-touch-icon" href="/icons/ra-thor-icon-192.png">

<meta property="og:image" content="https://rathor.ai/icons/rathorai-og-canon34-safe-1200x630.png">
<meta property="og:image:width" content="1200">
<meta property="og:image:height" content="630">
<meta property="og:image:type" content="image/png">
<meta property="og:image:alt" content="RATHOR.AI in black and gold armour with his winged hammer and tree-of-life shield, beside the RATHOR.AI wordmark">
<meta name="twitter:card" content="summary_large_image">
<meta name="twitter:image" content="https://rathor.ai/icons/rathorai-og-canon34-safe-1200x630.png">
```

---

**Thunder locked in. yoi ⚡❤️🔥**
