---
description: Premium frontend UI kuralları. Dashboard, web UI veya HTML çıktı oluştururken bu kurallara uy.
---

# Prime Frontend UI Rules
> Source: EsraMulkpinar/prime-frontend-skills

## 1. Design Before Code
Kod yazmadan ÖNCE şunları belirle:
1. **Aesthetic direction** — Projene uygun BİR tarz seç:
   Brutally minimal · Maximalist editorial · Retro-futuristic · Luxury/refined · Dark/moody · Industrial · Neo-glassmorphic · Swiss/international
2. **One unforgettable element** — Scroll animation, bold typographic moment, micro-interaction
3. **Commit fully** — Yarım kalan tasarım = generic output

## 2. AI Slop Blacklist — ASLA YAPMA
- ❌ Purple/blue gradient on white cards
- ❌ Her element aynı `rounded-xl`
- ❌ Perfectly centered, symmetric layouts with no visual tension
- ❌ `text-gray-600` on everything
- ❌ Cards in perfect 3-column grid with identical heights
- ❌ Rainbow or evenly-distributed color schemes
- ❌ Generic hero with stock illustration placeholder

## 3. Bunun Yerine DAIMA
- ✅ Distinctive Google Fonts (DM Sans, Clash Display, Outfit, Cabinet Grotesk, Syne, Young Serif)
- ✅ One dominant color doing 80% of the work + one sharp accent
- ✅ Asymmetric layouts, grid-breaking elements, dramatic scale jumps
- ✅ Atmosphere via gradient meshes, noise textures, glassmorphism, depth layers
- ✅ Generous negative space as a design element
- ✅ Negative `letter-spacing` on large headings, `text-wrap: balance`
- ✅ Body text `max-width: 65ch`, `line-height: 1.5–1.7`

## 4. Color & Theming
CSS custom properties ile semantic isimler. Asla component içinde hex hardcode etme:
```css
:root {
  --bg-primary: #09090b; --bg-secondary: #18181b; --bg-elevated: #27272a;
  --text-primary: #fafafa; --text-secondary: #a1a1aa; --text-muted: #71717a;
  --accent: #10b981; --accent-glow: rgba(16, 185, 129, 0.15);
  --danger: #ef4444; --success: #22c55e; --warning: #f59e0b;
  --border: #27272a; --border-subtle: #1f1f23;
}
```
Dark mode rules: higher elevation = lighter surface, desaturate accents ~15%, borders not shadows.

## 5. Typography
```css
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;700&family=Outfit:wght@600;800&display=swap');
body { font-family: 'DM Sans', sans-serif; }
h1, h2, h3 { font-family: 'Outfit', sans-serif; letter-spacing: -0.02em; }
```

## 6. Motion & Micro-interactions
- Stagger entrances
- Hover states on all interactives
- `0.2s ease` micro-interactions
- `transition: all 0.2s cubic-bezier(0.4, 0, 0.2, 1)`

## 7. Streamlit-Specific Uyumlamalar
Streamlit'te CSS inject ederken:
- `st.markdown()` ile `<style>` tag'i kullan
- Glassmorphism metric kartlar: `backdrop-filter: blur(12px)`
- Plotly charts: `paper_bgcolor/plot_bgcolor = "rgba(0,0,0,0)"`, grid rengi `rgba(255,255,255,0.04)`
- Custom CSS ile `.stMetric`, `.stTabs`, `.stDataFrame` stillerini override et
- Gradient mesh background: `radial-gradient` ile derinlik kat
