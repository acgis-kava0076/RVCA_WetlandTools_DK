# RVCA_WetlandTools_DK
Python Toolbox for a wetland refinement workflow. 

================================================================================
RVCA_WetlandTools_DK.pyt - CODE BREAKDOWN
================================================================================
This document walks through the toolbox file section by section, and explains 
what each block is doing and why.

The toolbox contains four tools, meant to be run in this order:
  1 - Build Wetland Probability Model
  2 - Threshold Sensitivity Analysis   (tune fp/fn thresholds BEFORE flagging)
  3 - Flag FP-FN Areas                 (using the tuned thresholds from Tool 2)
  4 - Compare FP-FN to New Wetlands    (full accuracy assessment / report)


--------------------------------------------------------------------------------
IMPORTS
--------------------------------------------------------------------------------
- arcpy, os, re, csv, json, pickle, traceback, numpy: standard toolkit for
  geoprocessing, file paths, name-sanitizing, CSV/JSON output, saving the
  trained model to disk, error reporting, and numeric array work.
- matplotlib, with matplotlib.use("Agg") set BEFORE importing pyplot: "Agg"
  is a non-interactive backend that doesn't need a display, which matters
  because this code runs inside ArcGIS Pro's geoprocessing engine, not a
  desktop GUI session - without forcing this backend, the chart-saving code
  in Tool 2 could fail or hang.
- sklearn.ensemble.RandomForestClassifier, wrapped in a try/except: if
  scikit-learn isn't installed in the active Python environment, the import
  fails quietly here and RandomForestClassifier is set to None. Tool 1
  checks for that None later and raises a clear error message instead of a
  confusing stack trace, since scikit-learn has to be added manually to
  ArcGIS Pro's default environment (see the "Random Forest" section below).


--------------------------------------------------------------------------------
class Toolbox
--------------------------------------------------------------------------------
Sets the display name/alias ArcGIS Pro shows in the Catalog pane, and lists the 
four tool classes so ArcGIS knows they exist. The order in this list is why the 
tools appear numbered 1-4 in the pane.


--------------------------------------------------------------------------------
SHARED HELPER FUNCTIONS (used by more than one tool)
--------------------------------------------------------------------------------

_ensure_dir(path)
  Creates a folder if it doesn't already exist, then returns the path.

_predictor_folder(out_ws, subfolder)
  Returns a scratch folder to write intermediate files into. the tool's 
  main output workspace ("out_ws") can be either a plain folder or a File 
  Geodatabase (.gdb). 
  You can't put loose .tif/.shp scratch files INSIDE a geodatabase 
  so this function checks the workspace type via arcpy.Describe, and if
  it's a geodatabase, it creates the scratch folder next to the .gdb (in
  its parent directory) instead of inside it. This is what lets every tool
  in this toolbox accept either a folder or a geodatabase as output without
  extra tool-specific logic.

_raster_to_full_array(raster_path, ref)
  Converts a raster on disk into a numpy array, guaranteed to line up
  cell-for-cell with whatever else you're comparing it to (via the "ref"
  dict, which fixes the lower-left corner, column count, and row count).
  Returns both the array and a boolean "nodata_mask" marking which cells
  were NoData.
  arcpy.RasterToNumPyArray requires a "nodata_to_value" that matches the 
  raster's own data type. An earlier version of this code always used np.nan 
  for that value, which works fine for floating-point rasters but crashes on 
  integer rasters (like the 0/1nmasks produced by Con()) with "Integer types 
  do not support NaN or infinite values". To avoid this, the model reads the 
  raster's real NoData value first and builds the mask by comparing the raw array
  against that value, THEN convert to float64 afterward.

_binary_presence_raster(in_fc, cellsize, out_path)
  Turns any polygon feature class into a clean, full-extent 0/1 raster:
  1 wherever a polygon exists, 0 everywhere else (no NoData gaps). Used
  on old wetlands, new wetlands, buffer zones. the model rasterizes
  by OBJECTID first (which leaves NoData outside the polygons), then runs
  Con(IsNull(...), 0, 1) to convert those NoData cells to an explicit 0.

_safe_token(value)
  Takes any raw value (a soil code, a land-use name, whatever) and turns
  it into something safe to use in a file name or field name - lowercase,
  non-alphanumeric characters replaced with underscores. Falls back to
  "unk" if the value sanitizes down to nothing (e.g. it was blank).

_one_hot_class_rasters(in_fc, class_field, out_folder, name_prefix,
                        cellsize, messages)
  This is the one-hot encoding engine used by Tool 1 for soils and
  land-use predictors. Given a polygon layer and a field on it (which can
  be text or numeric - a soil code like "ORG" or "CL" works exactly like
  a numeric code would), it:
    1. Finds every distinct value that actually appears in that field
       (via a SearchCursor), skipping nulls.
    2. For each distinct value, selects just the polygons matching that
       value (SelectLayerByAttribute), rasterizes that selection, and
       converts it into a clean binary raster (1 where that specific class
       is present, 0 elsewhere) using the same NoData-to-0 logic as
       _binary_presence_raster.
    3. Names each resulting raster/predictor "<prefix>_<sanitized value>",
       e.g. "soil_org", "soil_cl", "landuse_pavement".
  This is fully data-driven - there's no hardcoded list of soil types or
  land-use classes anywhere. Point it at a completely different area with
  a totally different soils schema, and it discovers whatever classes
  exist in that specific layer and builds predictors for them automatically.


================================================================================
TOOL 1 - BUILD WETLAND PROBABILITY MODEL
================================================================================

PURPOSE
  Trains a Random Forest classifier on terrain-derived predictors (plus
  optional soils/land-use predictors) using a ground-truth wetlands layer
  as positive examples, and outputs a continuous 0-1 probability raster -
  not a hard yes/no classification.

getParameterInfo()
  Defines the tool's input parameters as they appear in the ArcGIS Pro
  tool dialog: the DEM, the ground-truth wetlands layer, optional soils
  and land-use layers (each with an optional class field for one-hot
  predictors), how many positive/negative training points to generate,
  a fallback exclusion buffer distance (used only if no land-use layer is
  given), Random Forest hyperparameters (number of trees, max depth), and
  the output workspace/raster name.

execute() - walked through in order:

  1. Check for scikit-learn.
     If the earlier import failed (RandomForestClassifier is None), stop
     immediately with an explanation rather than crashing deep inside the
     training step later. This matters because scikit-learn does NOT ship
     in ArcGIS Pro's default "arcgispro-py3" environment - it has to be
     added by cloning that environment and installing it into the clone
     (Settings > Package Manager > Environment Manager > Clone, then Add
     Packages, then Activate, then restart Pro).

  2. Read parameters, set up the spatial analyst extension and workspace.

  3. Lock the raster grid.
     arcpy.env.snapRaster / cellSize / extent / outputCoordinateSystem are
     all set to match the DEM. This guarantees every derived raster built
     from this point on lines up cell-for-cell with the DEM, which matters
     enormously later when everything gets converted to numpy arrays and
     stacked together - misaligned grids would silently produce garbage.

  4. Compute DEM-derived predictors:
       - Slope (degrees)
       - Curvature
       - Flow Accumulation
       - TWI (Topographic Wetness Index) - computed manually as
         ln((flow accumulation + 1) / tan(slope in radians)), with a tiny
         epsilon substituted for slope=0 to avoid dividing by zero
       - Local minimum elevation (5-cell-radius circular focal minimum)
       - Relative elevation (DEM minus that local minimum) - a proxy for
         how low-lying a cell is relative to its immediate surroundings

  5. Optional soils predictors.
     If a soils layer AND a class field were both supplied, calls
     _one_hot_class_rasters() to build one binary predictor per soil
     class. If a soils layer was given WITHOUT a field, it's skipped
     entirely with a warning (rasterizing by OBJECTID would be
     meaningless as a predictor - it's an arbitrary ID, not a class code).

  6. Optional land-use predictors.
     Only built if a class field is explicitly supplied. If no field is
     given, land-use is used later purely as a source of negative training
     samples (see step 8) and never becomes a predictor itself.

  7. Rasterize the ground-truth wetlands layer (for training labels only -
     not yet a predictor).

  8. Generate training points.
     Positive points: CreateRandomPoints constrained to fall inside the
     ground-truth wetlands polygons, labeled WetClass=1.
     Negative points: this needs a source of "definitely not wetland"
     locations, and there are two paths:
       - If a land-use layer was supplied: negative points are constrained
         to fall inside it (using the user's own claim that this whole
         layer is "known non-wetland").
       - If no land-use layer was supplied: builds a buffer around the
         wetlands (radius = the "exclusion buffer" parameter), inverts it
         (Con(IsNull(buffer_raster), 1, 0)) to get everything OUTSIDE that
         buffer, converts that zone to a polygon, and draws negative
         points from there instead. The buffer exists to avoid drawing
         negative samples from the ambiguous edge zone right next to real
         wetlands.
     Both point sets get a WetClass field (1 or 0) and are merged into one
     feature class.

  9. Extract predictor values at training points.
     ExtractMultiValuesToPoints reads every predictor raster's value at
     every training point directly into new fields on the points feature
     class (much simpler than the old Sample() tool approach, since this
     keeps the WetClass label attached to each row automatically).

  10. Build the training arrays.
      FeatureClassToNumPyArray pulls WetClass + all predictor columns into
      a numpy structured array. y = the WetClass column; X = the stacked
      predictor columns. Includes a sanity check that at least 10 positive
      and 10 negative samples survived the extraction (catches cases where
      the wetlands/land-use layers don't actually overlap the DEM).

  11. Train the Random Forest.
      RandomForestClassifier with class_weight="balanced" - this
      compensates for the fact that negative (non-wetland) samples usually
      vastly outnumber positive (wetland) samples, so the model doesn't
      just learn to always predict "not wetland." random_state=42 is fixed
      so reruns with identical inputs are reproducible rather than
      randomly different each time.
      Feature importances are printed afterward, sorted highest-to-lowest,
      so you can see which predictors the model actually relied on.

  12. Save the trained model.
      Pickled to disk as a dict containing both the model object and the
      list of predictor names it was trained on (the names matter, because
      whatever score this model against later needs to feed it the exact
      same predictors in the exact same order).

  13. Score the full raster extent.
      This is the part that produces the actual probability raster:
        - Every predictor raster gets read into a numpy array via
          _raster_to_full_array(), all aligned to the DEM's grid.
        - Arrays get stacked into one big (n_pixels, n_predictors) array.
        - Cells that were NoData in ANY predictor are excluded from
          scoring (tracked via combined_nodata).
        - rf.predict_proba() is called only on the valid cells, and the
          probability of class "1" (wetland) is pulled out specifically -
          note this is looked up dynamically via
          list(rf.classes_).index(1) rather than assumed to be column 1,
          since scikit-learn doesn't guarantee column order.
        - The flat array of probabilities is reshaped back into a 2D grid
          and written out as a raster via NumPyArrayToRaster. Excluded
          (NoData) cells get a value of -1.0, which becomes the raster's
          NoData value.
        - DefineProjection is called afterward because NumPyArrayToRaster
          doesn't preserve spatial reference information on its own - the
          raster comes out geometrically correct but with an undefined
          coordinate system unless this step runs.


================================================================================
TOOL 2 - THRESHOLD SENSITIVITY ANALYSIS
================================================================================

PURPOSE
  Rather than guessing at fp_threshold/fn_threshold values for Tool 3 (or
  re-running Tool 3 + Tool 4 over and over to test different values), this
  tool sweeps a whole grid of candidate thresholds directly against the
  probability raster and ground truth in one pass, and recommends the
  threshold with the best F1 score for each of the two flag types. It also
  computes AUC-ROC, which tells you how good the model's separation is
  overall, independent of any single threshold choice.

MODULE-LEVEL HELPER FUNCTIONS (defined just above the Tool 2 class,
since they're specific to this tool's logic):

  _sweep(prob_vals, truth_vals, thresholds, mode)
    The core of the whole tool. Given a flat array of probability values,
    a flat array of ground-truth labels (1=truth says wetland, 0=truth
    says not-wetland), and a list of threshold values to test, this loops
    over every threshold and computes a full confusion matrix at each one.
    Two modes, matching the two different questions Tool 3 asks:
      "fp" mode: "flagged" means probability <= threshold (i.e., "this
        looks unlikely to really be wetland"). A flag counts as CORRECT
        if truth_vals == 0 at that cell (truth agrees it's not wetland).
      "fn" mode: "flagged" means probability >= threshold ("this looks
        like it really is wetland"). A flag counts as correct if
        truth_vals == 1.
    For every threshold it computes tp/fp/fn/tn counts, then derives
    precision, recall, false-positive-rate (fpr), F1, and what percentage
    of the whole zone got flagged (a rough "review workload" indicator).
    NaN results (e.g. precision when nothing was flagged) are converted to
    None so they serialize cleanly to JSON/CSV.

  _best_f1_row(rows)
    Simple max() over the swept rows by F1 score, skipping any rows where
    F1 came out as None (undefined).

  _roc_auc(rows)
    Computes the Area Under the ROC Curve from the swept (fpr, recall)
    pairs. Two things worth noting:
      - It explicitly adds anchor points at (0,0) and (1,1) before
        integrating, so the curve always spans the full unit square even
        if the threshold grid is coarse and doesn't naturally reach the
        extremes.
      - AUC is computed via straightforward trapezoidal integration
        (np.trapz) over the sorted points, rather than via a dedicated
        library function - this keeps the calculation transparent and
        tied exactly to the same threshold grid used everywhere else in
        the tool, rather than introducing sklearn's own internal
        threshold-selection logic (which can differ from a fixed grid).

  _write_csv(rows, path)
    Writes the full sweep (every threshold tested, with all its metrics)
    out as a CSV, so you can inspect or re-plot it yourself outside the
    tool if the recommended threshold isn't the one you actually want.

  _plot_sweep(ax, rows, best_row, title) / _plot_roc(ax, fpr, tpr, auc, title)
    Draw one matplotlib subplot each: precision/recall/F1 curves (with the
    recommended best-F1 point marked with a dot and annotation), and a
    standard ROC curve (with the diagonal "chance" line and AUC in the
    title), respectively. These get called four times total (FP sweep, FN
    sweep, FP ROC, FN ROC) to build the combined 2x2 chart.

Tool2_Threshold_Sensitivity_Analysis.execute() - walked through in order:

  1. Read parameters, lock the raster grid to the probability raster
     (same reasoning as Tool 1 - keeps everything aligned).

  2. Rasterize the three zone-defining layers into clean binary rasters
     using _binary_presence_raster(): old wetlands, new (ground truth)
     wetlands, and a buffer polygon built around old wetlands at the
     specified distance.

  3. Read everything into aligned numpy arrays via _raster_to_full_array(),
     then build two pixel masks that mirror exactly what Tool 3 will later
     evaluate:
       fp_zone_mask = cells inside old wetlands
       fn_zone_mask = cells inside the buffer but NOT inside old wetlands
     Both masks also exclude any cell where the probability raster itself
     was NoData.

  4. Pull out the actual probability and truth values for each zone
     (prob_fp/truth_fp and prob_fn/truth_fn) using the masks - from this
     point on, the calculation is running on flat 1D numpy arrays, not
     rasters, which is what makes the sweep fast even across dozens of
     threshold values.

  5. Build the threshold grid (0.0 to 1.0 in steps of the "step_size"
     parameter) and run _sweep() once for each zone.

  6. Write the two CSV sweep tables, find the best-F1 row for each zone,
     and compute AUC for each zone.

  7. Write the JSON summary (pixel counts, both AUC values, both
     recommended thresholds with their full metrics) and print the key
     numbers to the geoprocessing messages pane.

  8. Build and save the 2x2 chart (precision/recall/F1 vs threshold on
     top, ROC curve on bottom, one column per zone) as a PNG.


================================================================================
TOOL 3 - FLAG FP-FN AREAS
================================================================================

PURPOSE
  Applies a chosen fp_threshold/fn_threshold pair (ideally the ones Tool 2
  recommended) to actually produce flagged raster/polygon outputs showing
  where the old wetlands map likely has errors.

execute() - walked through in order:

  1. Read parameters, rasterize old wetlands and a buffer polygon around
     them (same buffer-zone logic as Tool 2, but here it's actually used
     to build the FN flag rather than just to evaluate it).

  2. Build the FP flag raster:
       Con((oldwet > 0) & (probability <= fp_threshold), 1, 0)
     "Cells that are mapped as old wetland, but where the model thinks
     wetland is unlikely" -> flagged as a probable false positive.

  3. Build the FN flag raster:
       Con(IsNull(oldwet) & (buffer > 0) & (probability >= fn_threshold), 1, 0)
     "Cells that are NOT mapped as old wetland, but are near existing
     wetlands and the model thinks wetland is likely" -> flagged as a
     probable false negative (a missed area).

  4. Save both flag rasters, working around a File Geodatabase bug.
     Con() with only {0,1} as possible output values gets stored as a
     1-bit raster. TIFF and Esri GRID formats both handle 1-bit fine, but
     the File Geodatabase raster format (FGDBR) has a long-standing bug
     where it can't reliably store 1-bit/2-bit rasters, and throws
     "ERROR 010240: Could not save raster dataset... with output format
     FGDBR" if you try. The workaround: save to a TIFF first (any format
     handles 1-bit), then use CopyRaster with an explicit
     pixel_type="8_BIT_UNSIGNED" to force the bit depth up before writing
     into the actual output workspace - this works the same whether that
     workspace is a folder or a geodatabase.
     Before each CopyRaster call, arcpy.Exists() + arcpy.management.Delete()
     explicitly remove any existing output first - CopyRaster does not
     reliably honor arcpy.env.overwriteOutput for raster datasets already
     sitting in a geodatabase (particularly once one has an attribute
     table attached), so this avoids a separate "table already exists"
     error on reruns.

  5. Mask before converting to polygons - this is the most important
     correctness fix in the whole tool.
     A raw Con() output raster has valid values (0 or 1) across its ENTIRE
     extent - both the "flagged" cells AND the "not flagged" cells are
     real, non-NoData values. RasterToPolygon converts every distinct
     value in a raster into polygons, with no concept of "the interesting
     value" - so converting the raw flag raster directly would produce
     polygons for BOTH classes, covering the raster's entire valid extent
     (which, because of how oldwet/buffer NoData propagates through the
     Con() conditions, ends up being the entire old-wetlands footprint for
     the FP raster, or the entire buffer-zone footprint for the FN
     raster) - not just the actual flagged sliver.
     The fix: SetNull(flag_raster == 0, flag_raster) converts every "0 =
     not flagged" cell to NoData, leaving ONLY the flagged (1) cells as
     valid data. RasterToPolygon on THIS masked raster produces polygons
     covering just the actual flagged area, which is what downstream
     area calculations (in Tool 4) actually need.

  6. Save the masked rasters to disk (again, RasterToPolygon works more
     reliably against a real file path than an unsaved in-memory Raster
     object - passing an unsaved Raster object directly into a conversion
     tool is a known source of workspace-dependent flakiness), delete any
     existing FP_polygons/FN_polygons outputs first (same overwrite-safety
     reasoning as the raster outputs), then run RasterToPolygon on each.


================================================================================
TOOL 4 - COMPARE FP-FN TO NEW WETLANDS
================================================================================

PURPOSE
  A full accuracy assessment: how good is the OLD wetlands map compared to
  the ground truth, independent of any flagging thresholds; and separately,
  how good are the FP/FN flags themselves at catching the real errors.

execute() - walked through in order:

  1. Read parameters. Explicitly deletes any leftover "in_memory" scratch
     feature classes from a previous run before starting (in_memory
     datasets can persist for the life of an ArcGIS Pro session, and
     arcpy.env.overwriteOutput doesn't always cover them the way it covers
     on-disk datasets).

  2. sum_area(fc) - a small helper defined inline: sums SHAPE@AREA across
     every feature in a feature class via a SearchCursor. Used repeatedly
     for every area-based calculation in this tool.

  3. Full confusion matrix between Old Wetlands and New Wetlands
     (independent of any flags):
       - old_total, new_total: total area of each layer.
       - tp_area: area of Old INTERSECT New (agreement).
       - commission_error_area = old_total - tp_area
         (area old_total = area(old ∩ new) + area(old - new), so
         subtracting tp_area from old_total gives the "old but not new"
         area directly, without ever needing to run an Erase tool - this
         matters because Erase requires a higher ArcGIS Pro license tier
         in some configurations, while Intersect plus this arithmetic
         does not.)
       - omission_error_area = new_total - tp_area, by the same logic.
       - precision (user's accuracy), recall (producer's accuracy), F1,
         and IoU/Jaccard are all derived from tp_area, commission_error_area,
         and omission_error_area using their standard formulas.

  4. Optional Overall Accuracy + Kappa (only computed if a study area
     boundary polygon was supplied, since they require knowing the true
     negative area - i.e., how much of the study area BOTH layers
     correctly agree is not wetland, which can't be known without a fixed
     total area to subtract everything else from):
       - tn_area = total_area - tp_area - commission_error_area - omission_error_area
       - overall_accuracy = (tp_area + tn_area) / total_area
       - Kappa uses the standard 2x2 categorical kappa formula: it builds
         the row/column marginals (how much area each layer calls
         "wetland" vs "not wetland" overall), computes the expected
         agreement by chance (pe), then Kappa = (observed_agreement - pe)
         / (1 - pe).

  5. FP/FN flag performance - precision AND recall, evaluated against the
     flag polygons from Tool 3:
       - fp_wrongly_flagged: area of FP_flag polygons that DO intersect
         New Wetlands (meaning the flag was wrong - it's still real
         wetland despite being flagged for likely removal).
       - fp_correctly_flagged = fp_total - fp_wrongly_flagged.
       - FP_flag_precision_pct = fp_correctly_flagged / fp_total (of what
         you flagged, how much was actually a real error).
       - FP_flag_recall_pct = fp_correctly_flagged / commission_error_area
         (of ALL the real commission error in the whole map, how much did
         the flag actually catch). This is the number that answers "are my
         thresholds too strict or too loose," which the precision number
         alone can't tell you.
       - The FN side mirrors this exactly, just checking whether FN_flag
         polygons DO intersect New Wetlands (a hit means the flag correctly
         identified real missed wetland).

  6. Review workload metrics:
       - pct_of_old_wetlands_flagged_for_removal: how much of the existing
         wetlands map is being flagged for manual review, as a plain
         percentage of its total size.
       - pct_of_omission_error_flagged_for_addition: same idea, comparing
         the FN flag's total size to the true omission error's total size.
         NOTE: this can legitimately exceed 100% - it's comparing total
         AREAS, not spatial overlap, so it can be well over 100% even when
         the actual overlap-based recall (step 5 above) is nowhere near
         100%. It answers "is the flagged area roughly the right SIZE for
         the problem," not "is it in the right PLACE" - use
         FN_flag_recall_pct for the latter.

  7. Assemble everything into one report dict (confusion_matrix,
     flag_performance, review_workload), write it to the requested JSON
     file, and also print it to the geoprocessing messages pane so it's
     visible immediately without opening the file.


================================================================================
A NOTE ON ERROR HANDLING
================================================================================
Every tool's execute() method follows the same pattern: wrap the whole
thing in try/except, and on any exception, print both a short error
message and the full Python traceback to the geoprocessing messages
(messages.addErrorMessage), then re-raise the exception. Re-raising matters
- it's what makes the tool actually show up as "Failed" in ArcGIS Pro's
Geoprocessing pane (with a red X) rather than quietly succeeding despite
an internal error.
================================================================================

