import numpy as np
import matplotlib.pyplot as plt
import cartopy.crs as ccrs
import cartopy.feature as cfeature
import cartopy.io.shapereader as shpreader
import matplotlib.patheffects as PathEffects
import matplotlib.gridspec as gridspec
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

plt.rcParams.update({
    'font.family': 'sans-serif',
    'font.sans-serif': ['Arial', 'Helvetica', 'DejaVu Sans'],
})

# ── 0. Unified palette ─────────────────────────────────────────────────
SLATE_900 = "#0f172a"
SLATE_700 = "#334155"
SLATE_500 = "#64748b"
SLATE_400 = "#94a3b8"
SLATE_300 = "#cbd5e1"

BLUE_DARK   = "#596F8C"   # heatmap dark end
BLUE_MID    = "#8FA0B3"
BLUE_PASTEL = "#DCE2E9"   # heatmap light end, used for country fill
AMBER       = "#f59e0b"

# ── 1. Task Definitions ─────────────────────────────────────────────────
# Full descriptive names live directly in the map now (no CY/YS/PH codes,
# no separate nomenclature box).
tasks = [
    {'name': 'Admin Yield', 'lon': -95.7, 'lat': 37.1, 'winner': 'Tabular FM', 'offset': (4, 3)},
    {'name': 'Admin Yield +\nStation Phenology', 'lon': 10.4, 'lat': 51.2, 'winner': 'Naive', 'offset': (5, 3)},
    {'name': 'Parcel Croptype', 'lon': -3.0, 'lat': 47.0, 'winner': 'Naive', 'offset': (-6, 5)},
    {'name': 'Pixel Yield', 'lon': -63.6, 'lat': -38.4, 'winner': 'EO-FM', 'offset': (5, -3)},
    {'name': 'Admin Yield', 'lon': -14.5, 'lat': 14.5, 'winner': 'Tabular FM', 'offset': (-6, -4)},
    {'name': 'Pixel Croptype', 'lon': 36.8, 'lat': -1.3, 'winner': 'Naive', 'offset': (-6, -4)},
]


class_styles = {
    'EO-FM':      {'marker': 's', 'color': "#0f4c5c", 'label': 'EO FMs'},              # deep teal
    'Tabular FM': {'marker': 'D', 'color': "#596f8c", 'label': 'Tabular FMs'},          # slate blue
    'Naive':      {'marker': 'o', 'color': "#c2593f", 'label': 'Supervised Baselines'}  # warm terracotta
}

# ── 2. Figure and Subplot Setup ─────────────────────────────────────────
fig = plt.figure(figsize=(9.5, 3.0), facecolor='white')

ax_left = fig.add_subplot(111, projection=ccrs.Robinson())
ax_left.set_position([0.26, 0.05, 0.45, 0.88])
# Crop to the region that actually matters (drop empty Arctic/Antarctic/Pacific)
ax_left.set_extent([-98, 55, -50, 58], crs=ccrs.PlateCarree())

# 110m resolution = simple, uncluttered outlines (not the detailed 50m version)
ax_left.add_feature(cfeature.OCEAN.with_scale('110m'), facecolor='white', zorder=0)
ax_left.add_feature(cfeature.LAND.with_scale('110m'), facecolor='white', edgecolor='none', zorder=0)
ax_left.add_feature(cfeature.COASTLINE.with_scale('110m'), linewidth=0.4, edgecolor=SLATE_400, zorder=1)
ax_left.add_feature(cfeature.BORDERS.with_scale('110m'), linewidth=0.3, edgecolor=SLATE_300, zorder=1)
ax_left.spines['geo'].set_visible(False)

ax_right = fig.add_axes([0.775, 0.18, 0.14, 0.59])

# ── 3. Shading the task countries ───────────────────────────────────────
country_fill = BLUE_PASTEL
task_countries = {'Germany', 'United States of America', 'Senegal', 'Argentina', 'Kenya', 'France'}

shpfilename = shpreader.natural_earth(resolution='110m', category='cultural', name='admin_0_countries')
reader = shpreader.Reader(shpfilename)

for country in reader.records():
    name = country.attributes['NAME']
    if name in task_countries:
        ax_left.add_geometries(
            [country.geometry], ccrs.PlateCarree(),
            facecolor=country_fill, edgecolor=BLUE_MID,
            linewidth=0.6, alpha=0.9, zorder=2,
        )

# ── 4. Plotting Task Markers + Labels (labels replace the old legend box) ──
txt_effect = [PathEffects.withStroke(linewidth=2.5, foreground='white')]

for t in tasks:
    style = class_styles[t['winner']]
    ax_left.plot(t['lon'], t['lat'], marker=style['marker'], markersize=6,
                 color=style['color'], markeredgecolor='white', markeredgewidth=1.0,
                 transform=ccrs.PlateCarree(), zorder=5)

    ox, oy = t['offset']
    ax_left.text(t['lon'] + ox, t['lat'] + oy, t['name'],
                 fontsize=7, color=SLATE_900,
                 transform=ccrs.PlateCarree(),
                 ha='left' if ox > 0 else 'right',
                 va='bottom' if oy > 0 else 'top',
                 path_effects=txt_effect, zorder=6, linespacing=1.2)

# Only the class legend remains — no nomenclature box (region/task codes are
# self-evident now that full names sit on the map).
handles = [plt.Line2D([0], [0], marker=s['marker'], color='w', markerfacecolor=s['color'],
                      markersize=6, label=s['label']) for s in class_styles.values()]
ax_left.legend(handles=handles, title="Best Performing Class",
               loc='lower right', bbox_to_anchor=(0.99, 0.02), frameon=True,
               facecolor='white', edgecolor=SLATE_300, fontsize=7.5, title_fontsize=8.5)

# ── 5. Right Panel — axes shown as outward arrows, not a radar chart ─────
# A radar/spider chart implies a measured value on each axis. We don't have
# performance values here — this panel is just naming the dimensions along
# which tasks differ. Arrows radiating from a point communicate "these are
# the axes of variation" without implying any quantity.
ax_right.set_xlim(-1.2, 1.2)
ax_right.set_ylim(-2.0, 1.2)
ax_right.set_aspect('equal')
ax_right.axis('off')

axis_labels = [
    ("Spatial\nUnit", 90),
    ("Farming\nSystem", 90 - 72),
    ("Split\nDesign", 90 - 2 * 72),
    ("Target\nType", 90 - 3 * 72),
    ("Dataset\nSize", 90 - 4 * 72),
]

for name, angle in axis_labels:
    rad = np.deg2rad(angle)
    x, y = np.cos(rad), np.sin(rad)

    arrow = FancyArrowPatch((0, 0), (0.85 * x, 0.85 * y),
                             arrowstyle='-|>', mutation_scale=12,
                             linewidth=1.6, color=BLUE_DARK, zorder=3)
    ax_right.add_patch(arrow)

    ha = "center" if abs(x) < 0.3 else ("left" if x > 0 else "right")
    va = "bottom" if y > 0.3 else ("top" if y < -0.3 else "center")
    ax_right.text(1.05 * x, 1.05 * y, name, ha=ha, va=va,
                  fontsize=8, color=SLATE_900, linespacing=1.15)

# Central hub the arrows emerge from
ax_right.scatter(0, 0, s=45, color=SLATE_900, edgecolor='white', linewidth=1.2, zorder=6)

ax_right.text(0, -1.9, "Axes of\nTask Heterogeneity",
              ha="center", va="top", fontsize=8.5, fontweight="bold",
              color=SLATE_900, linespacing=1.15)

# Subtle vertical divider line
divider = plt.Line2D([0.72, 0.72], [0.03, 0.97], color=SLATE_300, linewidth=0.5, alpha=0.8, transform=fig.transFigure)
fig.add_artist(divider)

plt.savefig('teaser_v4.png', dpi=300, bbox_inches='tight', facecolor='white')
plt.savefig('teaser_v4.pdf', format='pdf', bbox_inches='tight', facecolor='white')
plt.show()