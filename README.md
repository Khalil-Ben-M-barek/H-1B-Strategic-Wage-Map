# H-1B Strategic Wage Map

An interactive geovisualization and decision-support application for
exploring H-1B prevailing wage levels across U.S. occupations and
geographic areas.

The application uses Department of Labor prevailing wage data to help
users compare occupations, inspect wage thresholds by location, exclude
unsuitable regions, and maintain a personalized occupation ranking.

**[Live Application](https://h-1b-strategic-wage-map.onrender.com/)**

## Features

-   **Interactive data visualization:** State-hexagon and county-level
    choropleth maps for interpreting salary and location thresholds,
    alongside an interactive occupation ranking table.
-   **Occupation comparison:** Side-by-side maps and a difference map
    for comparing the wage levels of two occupations across geographic
    areas.
-   **Region filtering:** Click-to-exclude states and counties, with
    exclusions synchronized across the maps.
-   **Occupation combinations:** Combine multiple occupations using
    strictest, average, or lenient wage-threshold modes.
-   **State and county inspection:** Inspect individual states and their
    county-level wage distributions.
-   **Personalized rankings:** Filter occupations by salary range,
    target wage level, and optionally state; pin or remove entries to
    create a custom ranking.
-   **Persistent state:** Browser storage preserves exclusions, ranking
    changes, and filter settings across sessions.
-   **Mobile touch controls:** Long-press inspection and two-finger map
    panning and zooming.

## Screenshots

### State inspection and occupation comparison

<p align="center">
  <img src="docs/images/quick_single_state_inspections_and_comparisons.png" width="900" alt="Quick single state inspections and comparisons">
</p>
<p align="center">
  <em>Inspecting individual states and comparing their county-level wage level distributions.</em>
</p>

<p align="center">
  <img src="docs/images/interactive_comparison_view.png" width="900" alt="Interactive map comparison with an additional difference map">
</p>
<p align="center">
  <em>Comparing two occupations across geographic areas using side-by-side maps and an easy to read difference map.</em>
</p>

### State and county exclusions

<p align="center">
  <img src="docs/images/state_hexagon_exclusions.png" width="48%" alt="Personalized occupation ranking table">
  &nbsp;
  <img src="docs/images/county_level_exclusions.png" width="48%" alt="County level exclusions">
</p>
<p align="center">
  <em>Filtering out unsuitable regions.</em>
</p>

### Occupation ranking

<p align="center">
  <img src="docs/images/personalized_occupation_ranking_table.png" width="900" alt="Personalized occupation ranking table">
</p>
<p align="center">
  <em>Filtering and pinning occupations to create a personalized ranking.</em>
</p>

## Technology

-   Python
-   Dash
-   Plotly
-   JavaScript
-   GeoJSON and TopoJSON

## Data

The application uses U.S. Department of Labor prevailing wage data:

-   [FLAG -- Prevailing Wage
    Data](https://flag.dol.gov/wage-data/wage-data-downloads)

County-level geographical boundaries are based on U.S. county TopoJSON
data.

## Documentation

-   [Technical Documentation](docs/technical-documentation.md)
