# Technical Documentation

This document describes the data processing, visualization, application architecture, and interaction mechanisms used by the H-1B Strategic Wage Map.

## Data Pipeline

Occupational codes are standardized by removing decimal extensions from
SOC codes. Geographic area-to-state mappings are constructed from the
geographic, county, and cost-of-living datasets, prioritizing existing
state identifiers and extracting primary state abbreviations from area
descriptions when necessary.

County names are normalized by removing administrative suffixes such as
"county", "parish", "borough", and "municipality", and matched against
wage area definitions using state FIPS code and normalized names.

County-to-area mappings, state FIPS codes, and a 1:10m TopoJSON of U.S.
counties are loaded once at start-up.

Prevailing wage data is converted into a tabular structure indexed by
geographic area and standardized SOC code. Records with any missing wage
levels or thresholds outside the range of \$10,000 to \$5,000,000 are
discarded. Only records containing all four thresholds (L1 through L4)
are retained.

For spatial rendering, instead of precise floating-point numbers, the
county TopoJSON file stores coordinates as chains of integer deltas, which drastically compresses file size and speeds up network transfer times. The
delta-encoded arcs are reconstructed cumulatively and transformed using
the topology's scale and translation parameters. Polygon rings are
reconstructed by concatenating referenced arcs (with negative indices denoting reversed path traversal), removing shared
endpoints to avoid duplicate coordinates, and explicitly closing rings
when necessary.

County GeoJSON is cached by state to avoid repeatedly filtering the full
geographical dataset, while the cached state-level and county-level wage
lookup functions use sorted occupation-code tuples to keep cache keys
consistent.

## Occupation Combination

When the user selects a set of occupations, the thresholds of each area
are merged by one of three combine modes:

- **Strictest** uses the highest wage threshold across the selected occupations for each level and region (requires a salary that meets the highest threshold of every selected job).
- **Lenient** uses the lowest wage threshold across the selected occupations for each level and region (requires only a salary that meets the lowest threshold among the selected jobs).
- **Average** uses the mean of each wage threshold across the selected occupations for each level and region.

County maps classify the merged thresholds of the wage area that each
county belongs to, while state hexagons first collapse the areas of a
state into one set of thresholds with the median and then apply the same
classification rule.

## Visualization Design

### State-Hexagon Map

Each state is a regular hexagon placed on a custom offset grid with
equal axis scaling to keep the hexagons regular at any window size.

Instead of one trace per state, hexagon outlines are batched into one
polygon trace per distinct fill and border color, meaning that the figure contains at most seven fill traces (five levels, "No data", "Excluded") plus one label trace and one hit-target trace, independent of the number of states. Because filled
polygons do not report per-polygon hover and click events, a nearly
transparent marker is placed at each hexagon center as the interactive
target, carrying the state code and tooltip text as custom data.

### County Choropleth

Counties are drawn on a basemap with a discrete color scale. Each county receives an integer code (−2 excluded, −1 no data, 0–4 for the five levels). The county
geometry is not embedded in the figure. Instead, the figure carries only
a URL, and the browser downloads the GeoJSON for the whole country or
for the inspected state from a dedicated server route that serves the
per-state cache with a one-hour HTTP cache lifetime so that the geometry is downloaded once and reused by all four maps.

### Difference Map

For jobs A and B, the difference is the wage level triggered by job A
minus the wage level triggered by job B. Blue means that job A can
trigger a higher level, red means that job B can, and gray means the same level.

The color is read off a diverging palette at position $t = (4 - \Delta)/8$ (with $\Delta \in \{-4, \dots, 4\}$ the difference), interpolating linearly between blue $c_B$, light gray $c_G$ and red $c_R$:

$$c(t) = \begin{cases} (1 - 2t)\, c_B + 2t\, c_G, & t < \tfrac{1}{2}, \\ (2 - 2t)\, c_G + (2t - 1)\, c_R, & t \ge \tfrac{1}{2}. \end{cases}$$

The nine possible differences are rendered as nine discrete bands, plus
two extra bands for "No data" and "Excluded". The hover text names the
job that triggers the higher level in plain words.

## System Architecture

The front end is a single-page Dash application. Three mutually
exclusive views are driven by a radio selector:

1. **Map explorer:** Simplified state hexagons or detailed county
    choropleth maps with click/touch toggle exclusions and quick state
    or county inspections.
2. **Compare two jobs:** Side-by-side maps with a supplementary
    difference map whose diverging colors describe the size of the wage
    level gap.
3. **Rank occupations:** A DataTable that for a chosen salary range,
    state (optional), and target level returns every occupation ordered
    by the salary required to trigger that level. The table's rows can
    be pinned or deleted to create a custom ranking.

All exclusion sets, pin dictionaries, and filter values are stored in
`dcc.Store` components with `storage_type="local"`, giving cross-session
persistence without a server-side user database. Map figures are
generated by Plotly and a custom JavaScript controller handles touch
inputs.

### Shared Interaction State

Clicks on any of the four maps are handled by a single callback. It
identifies the region from the custom data of the clicked point,
treating a two-letter code as a state and a numeric code, padded to five
digits, as a county FIPS code, and toggles the region in the
corresponding exclusion set.

Since all maps read the same sets, an exclusion made in the explorer is
immediately visible in the comparison maps. Two reset buttons clear
either all exclusions or only those of the inspected state.

### Control Synchronization

Several controls update each other so that the interface never shows an
inconsistent combination:

- Choosing a county sets the state drop-down from the first two digits
    of its FIPS code.
- Choosing a different state clears a county that does not belong to
    it.
- Inspecting a region while in the ranking or state-hexagon view
    switches the map to the explorer or county detail views,
    respectively.
- Selecting occupations returns to the explorer and pre-fills jobs A
    and B of the comparison with the first two selected occupations.

The comparison callback returns immediately unless the comparison view
is active, so three maps are never computed for a hidden panel.

### Camera Persistence

Redrawing the figure after every filter change would normally reset the
user's pan and zoom. The server therefore reads the current camera and
reapplies it, but only when no navigation control is changed, and it
also discards a camera that is inconsistent with the active context.

When the inspected state, county, detail mode, or view changes, the
figure is tagged with a "force" revision key and the map camera moves to
the new center and zoom directly. Double-clicking a map resets it to the
contiguous United States.

## Occupation Ranking

For a desired level (L1--L4) and an optional state filter, the ranking
view computes for every occupation the salary required to trigger that
level.

Occupations whose required salary falls outside the user's minimum and
maximum salary are removed. Invalid or empty bounds fall back to zero
and infinity, respectively, and a message under each field reports the
fallback. The remaining occupations are sorted by required salary in ascending order (reversible at user's discretion), with ties broken alphabetically.

Users may pin an occupation by typing a position $p$ into the table.
Unpinned rows are sorted first, and pinned rows are then inserted in
ascending order of their specified positions at index $\lfloor p \rfloor - 1$ clamped to the bounds of the list. Ranks are renumbered.

A non-numeric pin is ignored and flagged with a warning. Deletion uses the table's built-in row delete button. The callback detects deletions by comparing the occupation codes it expects against those still present in the table, adds the missing codes to the persisted exclusion store, and drops their pins. Pins and deletions are stored in the browser, and two
reset buttons restore either of them.

## Mobile Interaction

Touch screens have no hover state, so the controller implements a state
machine:

- A quick tap toggles the exclusion of the touched region.
- A press held for 320 ms switches to an inspecting state in which
    sliding the finger shows the wage details of the region under it in
    a panel below the map.
- Lifting the finger freezes that panel so that it stays readable.
- Panning and zooming are reserved for two fingers only.

The press timer is canceled if the finger moves more than 28 px first,
so that a swipe is not mistaken for an inspection. The click event is
suppressed during inspection, both by blocking the DOM event and by wrapping the figure's event emitter, so inspecting a region never excludes it
by accident.

Only one tooltip panel is shown at a time across the four maps and its text is the same string used for the desktop hover, just without the "click to" instruction lines since they do not apply to touch devices. The inspected tooltip is also re-applied after each redraw so that it
survives a filter change.

### Responsive Layout

The server shrinks the figures for requests that identify as mobile (240
px map height, smaller margins and labels, a horizontal color bar), and
on phones the control panel collapses into a single column.

On larger screens the control panel is laid out once at a fixed design
width of 1460 px and uniformly scaled down with a CSS transform when the window is narrower, with its container height adjusted to avoid empty space.

## Data Source

- [U.S. Department of Labor -- FLAG Prevailing Wage
    Data](https://flag.dol.gov/wage-data/wage-data-downloads)
