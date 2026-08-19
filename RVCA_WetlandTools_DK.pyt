# -*- coding: utf-8 -*-
"""
Filename: RVCA_WetlandTools_DK.pyt
Author: Daniel Kavanagh
Sponsor: Chris Czerwinski
Date: 2026-07-19
Last Modified: 2026-07-19

Purpose: RVCA CAPSTONE Project For 26S_GIS4309_300 GIS Project

Description: This workflow takes a DEM and creates a probability raster with values
             indicating how likely that pixel is to be wetland. Using an updated wetland
             polygon the model tunes thresolds for flaging based on wetland traing points 
             and non-wetland training points. finally, the model creates two polygon layers
             showing False positive wetlands (FP) and False negative wetlands (FN).

The toolbox contains four tools, meant to be run in this order:
  1 - Build Wetland Probability Model
  2 - Threshold Sensitivity Analysis   (tune fp/fn thresholds BEFORE flagging)
  3 - Flag FP-FN Areas                 (using the tuned thresholds from Tool 2)
  4 - Compare FP-FN to New Wetlands    (full accuracy assessment / report)
"""

import arcpy
import os
import re
import csv
import json
import pickle
import traceback
import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

try:
    from sklearn.ensemble import RandomForestClassifier
except ImportError:
    RandomForestClassifier = None


class Toolbox(object):
    def __init__(self):
        self.label = "RVCA_WetlandTools_DK"
        self.alias = "RVCA_WetlandTools_DK"
        self.tools = [
            Tool1_Build_Wetland_Probability_Model,
            Tool2_Threshold_Sensitivity_Analysis,
            Tool3_Flag_FP_FN_Areas,
            Tool4_Compare_FP_FN_to_New_Wetlands,
        ]


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------

def _ensure_dir(path):
    """Creates a folder if it doesn't already exist, then returns the path."""
    if not os.path.exists(path):
        os.makedirs(path)
    return path


def _predictor_folder(out_ws, subfolder):
    """Return (and create) a scratch folder next to the output workspace."""
    ws_desc = arcpy.Describe(out_ws)
    if ws_desc.workspaceType == "FileSystem":
        base = out_ws
    else:
        base = os.path.dirname(out_ws)
    return _ensure_dir(os.path.join(base, subfolder))


def _raster_to_full_array(raster_path, ref):
    """
    Read a raster into a numpy array aligned exactly to `ref`
    (a dict with lower_left, ncols, nrows) and return
    (array, nodata_mask) where nodata_mask is True at NoData cells.

    RasterToNumPyArray's nodata_to_value must match the raster's own
    dtype - passing np.nan for an integer raster (e.g. a 0/1 mask
    produced by Con()) raises "Integer types do not support NaN or
    infinite values". So instead of forcing everything to NaN, model reads
    each raster's real NoData sentinel (whatever type it is) and builds
    the mask by comparing against that sentinel.
    """
    r = arcpy.Raster(raster_path)
    nodata_val = r.noDataValue

    if nodata_val is None:
        arr_raw = arcpy.RasterToNumPyArray(
            raster_path,
            lower_left_corner=ref["lower_left"],
            ncols=ref["ncols"],
            nrows=ref["nrows"])
        mask = np.zeros(arr_raw.shape, dtype=bool)
    else:
        arr_raw = arcpy.RasterToNumPyArray(
            raster_path,
            lower_left_corner=ref["lower_left"],
            ncols=ref["ncols"],
            nrows=ref["nrows"],
            nodata_to_value=nodata_val)
        mask = (arr_raw == nodata_val)

    arr = arr_raw.astype(np.float64)
    return arr, mask


def _binary_presence_raster(in_fc, cellsize, out_path):
    """Rasterize a polygon fc to a clean full-extent 0/1 presence raster."""
    from arcpy.sa import Con, IsNull, Raster
    raw_path = out_path.replace(".tif", "_raw.tif")
    oid_field = arcpy.Describe(in_fc).OIDFieldName
    arcpy.conversion.PolygonToRaster(
        in_fc, oid_field, raw_path, "CELL_CENTER", "", cellsize)
    binary = Con(IsNull(Raster(raw_path)), 0, 1)
    binary.save(out_path)
    return out_path


def _safe_token(value):
    """Turn an arbitrary field value into a filesystem/field-safe token."""
    token = re.sub(r"[^0-9A-Za-z]+", "_", str(value)).strip("_").lower()
    return token if token else "unk"


def _one_hot_class_rasters(in_fc, class_field, out_folder, name_prefix,
                            cellsize, messages):
    """
    Discover every unique value present in `class_field` on `in_fc` and
    rasterize a binary (0/1) presence raster for each one. Returns
    (list_of_raster_paths, list_of_predictor_names). Fully data-driven -
    no hardcoded class list, so it works unchanged on a different area's
    soils/land-use layer even if that layer uses a completely different
    set of class names or a different field.
    """
    field_info = arcpy.ListFields(in_fc, class_field)[0]
    is_text = field_info.type == "String"

    unique_vals = sorted({
        row[0] for row in arcpy.da.SearchCursor(in_fc, [class_field])
        if row[0] is not None
    }, key=str)

    if not unique_vals:
        messages.addWarningMessage(
            "No non-null values found in field '{}' - skipping "
            "one-hot predictors for {}.".format(class_field, name_prefix))
        return [], []

    delim_field = arcpy.AddFieldDelimiters(in_fc, class_field)
    raster_paths, raster_names = [], []
    lyr_name = "onehot_lyr_{}".format(name_prefix)

    for val in unique_vals:
        token = _safe_token(val)
        messages.addMessage(
            "  one-hot predictor: {}_{} (value = {!r})".format(
                name_prefix, token, val))

        if arcpy.Exists(lyr_name):
            arcpy.management.Delete(lyr_name)
        arcpy.management.MakeFeatureLayer(in_fc, lyr_name)

        if is_text:
            where = "{} = '{}'".format(delim_field, str(val).replace("'", "''"))
        else:
            where = "{} = {}".format(delim_field, val)
        arcpy.management.SelectLayerByAttribute(lyr_name, "NEW_SELECTION", where)

        raw_path = os.path.join(out_folder, "{}_{}_raw.tif".format(name_prefix, token))
        out_path = os.path.join(out_folder, "{}_{}.tif".format(name_prefix, token))
        oid_field = arcpy.Describe(in_fc).OIDFieldName
        arcpy.conversion.PolygonToRaster(
            lyr_name, oid_field, raw_path, "CELL_CENTER", "", cellsize)

        binary = arcpy.sa.Con(arcpy.sa.IsNull(arcpy.Raster(raw_path)), 0, 1)
        binary.save(out_path)

        raster_paths.append(out_path)
        raster_names.append("{}_{}".format(name_prefix, token))

    if arcpy.Exists(lyr_name):
        arcpy.management.Delete(lyr_name)

    return raster_paths, raster_names


# ---------------------------------------------------------------------------
# Tool 1 - Build Wetland Probability Model
# ---------------------------------------------------------------------------

class Tool1_Build_Wetland_Probability_Model(object):
    def __init__(self):
        self.label = "1 - Build Wetland Probability Model"
        self.description = ("Train a Random Forest on DEM-derived predictors "
                             "(plus optional soils / land-use predictors) and "
                             "output a continuous wetland probability raster.")

    def getParameterInfo(self):
        p_dem = arcpy.Parameter(
            displayName="Input DEM", name="in_dem",
            datatype="Raster Layer", parameterType="Required", direction="Input")

        p_newwet = arcpy.Parameter(
            displayName="New Wetlands (Ground Truth / Positive Class)",
            name="in_new_wetlands",
            datatype="Feature Layer", parameterType="Required", direction="Input")
        p_newwet.filter.list = ["Polygon"]

        p_soils = arcpy.Parameter(
            displayName="Soils Layer (Optional Predictor)",
            name="in_soils", datatype="Feature Layer",
            parameterType="Optional", direction="Input")
        p_soils.filter.list = ["Polygon"]

        p_soils_field = arcpy.Parameter(
            displayName="Soils Class Field (any text or numeric field - "
                         "each unique value becomes its own predictor)",
            name="in_soils_field", datatype="Field",
            parameterType="Optional", direction="Input")
        p_soils_field.parameterDependencies = [p_soils.name]
        p_soils_field.filter.list = ["Short", "Long", "Float", "Double", "Text"]

        p_landcover = arcpy.Parameter(
            displayName="Land Use Layer (Known NON-Wetland)",
            name="in_landcover", datatype="Feature Layer",
            parameterType="Optional", direction="Input")
        p_landcover.filter.list = ["Polygon"]

        p_landcover_field = arcpy.Parameter(
            displayName="Land Use Class Field (optional - leave blank unless "
                         "you also want land-use type itself as a predictor; "
                         "each unique value becomes its own one-hot predictor)",
            name="in_landcover_field", datatype="Field",
            parameterType="Optional", direction="Input")
        p_landcover_field.parameterDependencies = [p_landcover.name]
        p_landcover_field.filter.list = ["Short", "Long", "Float", "Double", "Text"]

        p_num_pos = arcpy.Parameter(
            displayName="Number of Positive (Wetland) Training Points",
            name="num_positive_points", datatype="Long",
            parameterType="Required", direction="Input")
        p_num_pos.value = 1500

        p_num_neg = arcpy.Parameter(
            displayName="Number of Negative (Non-Wetland) Training Points",
            name="num_negative_points", datatype="Long",
            parameterType="Required", direction="Input")
        p_num_neg.value = 1500

        p_buffer_dist = arcpy.Parameter(
            displayName="Exclusion Buffer Around Wetlands (meters) "
                         "[used only if no Land Use layer is supplied]",
            name="exclusion_buffer_m", datatype="Double",
            parameterType="Required", direction="Input")
        p_buffer_dist.value = 200

        p_n_trees = arcpy.Parameter(
            displayName="Random Forest - Number of Trees",
            name="rf_n_estimators", datatype="Long",
            parameterType="Required", direction="Input")
        p_n_trees.value = 500

        p_max_depth = arcpy.Parameter(
            displayName="Random Forest - Max Tree Depth (0 = unlimited)",
            name="rf_max_depth", datatype="Long",
            parameterType="Required", direction="Input")
        p_max_depth.value = 0

        p_out_ws = arcpy.Parameter(
            displayName="Output Workspace (Folder or GDB)",
            name="out_workspace", datatype="Workspace",
            parameterType="Required", direction="Input")

        p_out_name = arcpy.Parameter(
            displayName="Output Probability Raster Name",
            name="out_prob_name", datatype="String",
            parameterType="Required", direction="Input")
        p_out_name.value = "Wetland_Prob"

        return [p_dem, p_newwet, p_soils, p_soils_field, p_landcover,
                p_landcover_field, p_num_pos, p_num_neg, p_buffer_dist,
                p_n_trees, p_max_depth, p_out_ws, p_out_name]

    def execute(self, parameters, messages):
        try:
            if RandomForestClassifier is None:
                raise RuntimeError(
                    "scikit-learn is not available in this Python environment. "
                    "Clone the arcgispro-py3 environment and run "
                    "'conda install scikit-learn' in the clone, then activate it "
                    "(Settings > Package Manager > Environment Manager) and "
                    "restart ArcGIS Pro.")

            from arcpy.sa import (Slope, Curvature, FlowAccumulation, Con,
                                   Raster, FocalStatistics, IsNull, EucDistance,
                                   ExtractMultiValuesToPoints)

            arcpy.CheckOutExtension("Spatial")
            arcpy.env.overwriteOutput = True

            dem_layer = parameters[0].valueAsText
            in_newwet = parameters[1].valueAsText
            in_soils = parameters[2].valueAsText
            soils_field = parameters[3].valueAsText
            in_landcover = parameters[4].valueAsText
            landcover_field = parameters[5].valueAsText
            num_pos = int(parameters[6].value)
            num_neg = int(parameters[7].value)
            buffer_m = float(parameters[8].value)
            n_estimators = int(parameters[9].value)
            max_depth = int(parameters[10].value)
            out_ws = parameters[11].valueAsText
            out_name = parameters[12].valueAsText

            arcpy.env.workspace = out_ws
            arcpy.env.scratchWorkspace = out_ws

            predictor_folder = _predictor_folder(out_ws, "predictors")
            training_folder = _ensure_dir(os.path.join(predictor_folder, "training"))

            dem = Raster(dem_layer)
            cellsize = dem.meanCellWidth

            arcpy.env.snapRaster = dem
            arcpy.env.cellSize = cellsize
            arcpy.env.extent = dem.extent
            arcpy.env.outputCoordinateSystem = dem

            messages.addMessage("Computing DEM-derived predictors...")

            slope_path = os.path.join(predictor_folder, "slope.tif")
            Slope(dem, "DEGREE").save(slope_path)

            curv_path = os.path.join(predictor_folder, "curvature.tif")
            Curvature(dem).save(curv_path)

            fa_path = os.path.join(predictor_folder, "flowacc.tif")
            FlowAccumulation(dem).save(fa_path)

            slope_rad = Raster(slope_path) * 3.14159265 / 180.0
            twi = arcpy.sa.Ln(
                (Raster(fa_path) + 1) /
                Con(slope_rad == 0, 0.000001, arcpy.sa.Tan(slope_rad))
            )
            twi_path = os.path.join(predictor_folder, "twi.tif")
            twi.save(twi_path)

            local_min_path = os.path.join(predictor_folder, "local_min.tif")
            FocalStatistics(dem, "Circle 5 CELL", "MINIMUM", "DATA").save(local_min_path)

            rel_elev_path = os.path.join(predictor_folder, "rel_elev.tif")
            (dem - Raster(local_min_path)).save(rel_elev_path)

            predictor_paths = [slope_path, curv_path, fa_path, twi_path,
                               local_min_path, rel_elev_path]
            predictor_names = ["slope", "curvature", "flowacc", "twi",
                               "local_min", "rel_elev"]

            if in_soils and soils_field:
                messages.addMessage("Building one-hot soils predictors...")
                soil_paths, soil_names = _one_hot_class_rasters(
                    in_soils, soils_field, predictor_folder, "soil",
                    cellsize, messages)
                predictor_paths.extend(soil_paths)
                predictor_names.extend(soil_names)
            elif in_soils:
                messages.addWarningMessage(
                    "Soils layer supplied without a class field - skipping it "
                    "as a predictor (OBJECTID is not a meaningful value).")

            if in_landcover:
                if landcover_field:
                    messages.addMessage("Building one-hot land-use predictors...")
                    lc_paths, lc_names = _one_hot_class_rasters(
                        in_landcover, landcover_field, predictor_folder,
                        "landuse", cellsize, messages)
                    predictor_paths.extend(lc_paths)
                    predictor_names.extend(lc_names)

            wetland_r_path = os.path.join(predictor_folder, "newwet_r.tif")
            oid_field = arcpy.Describe(in_newwet).OIDFieldName
            arcpy.conversion.PolygonToRaster(
                in_newwet, oid_field, wetland_r_path, "CELL_CENTER", "", cellsize)

            messages.addMessage("Generating positive (wetland) training points...")
            pos_pts = os.path.join(training_folder, "pos_pts.shp")
            arcpy.management.CreateRandomPoints(
                training_folder, "pos_pts.shp",
                constraining_feature_class=in_newwet,
                number_of_points_or_field=num_pos,
                minimum_allowed_distance="0 Meters")
            arcpy.management.AddField(pos_pts, "WetClass", "SHORT")
            arcpy.management.CalculateField(pos_pts, "WetClass", "1", "PYTHON3")

            messages.addMessage("Generating negative (non-wetland) training points...")
            neg_pts = os.path.join(training_folder, "neg_pts.shp")
            if in_landcover:
                arcpy.management.CreateRandomPoints(
                    training_folder, "neg_pts.shp",
                    constraining_feature_class=in_landcover,
                    number_of_points_or_field=num_neg,
                    minimum_allowed_distance="0 Meters")
            else:
                buffer_fc = os.path.join(training_folder, "wetland_buffer.shp")
                arcpy.analysis.Buffer(in_newwet, buffer_fc, "{} Meters".format(buffer_m))
                buffer_r_path = os.path.join(predictor_folder, "wetland_buffer_r.tif")
                arcpy.conversion.PolygonToRaster(
                    buffer_fc, arcpy.Describe(buffer_fc).OIDFieldName,
                    buffer_r_path, "CELL_CENTER", "", cellsize)
                far_zone = Con(IsNull(Raster(buffer_r_path)), 1, 0)
                far_zone_path = os.path.join(predictor_folder, "far_from_wetland.tif")
                far_zone.save(far_zone_path)
                far_zone_poly = os.path.join(training_folder, "far_zone_poly.shp")
                arcpy.conversion.RasterToPolygon(
                    Con(Raster(far_zone_path) == 1, 1), far_zone_poly,
                    "SIMPLIFY", "VALUE")
                arcpy.management.CreateRandomPoints(
                    training_folder, "neg_pts.shp",
                    constraining_feature_class=far_zone_poly,
                    number_of_points_or_field=num_neg,
                    minimum_allowed_distance="0 Meters")

            arcpy.management.AddField(neg_pts, "WetClass", "SHORT")
            arcpy.management.CalculateField(neg_pts, "WetClass", "0", "PYTHON3")

            training_pts = os.path.join(training_folder, "training_pts.shp")
            arcpy.management.Merge([pos_pts, neg_pts], training_pts)

            messages.addMessage("Extracting predictor values at training points...")
            in_raster_list = [[p, n] for p, n in zip(predictor_paths, predictor_names)]
            ExtractMultiValuesToPoints(training_pts, in_raster_list, "NONE")

            field_names = ["WetClass"] + predictor_names
            arr = arcpy.da.FeatureClassToNumPyArray(
                training_pts, field_names, skip_nulls=True)

            y = arr["WetClass"].astype(int)
            X = np.column_stack([arr[n].astype(float) for n in predictor_names])

            n_pos_final = int((y == 1).sum())
            n_neg_final = int((y == 0).sum())
            messages.addMessage(
                "Training samples after extraction: {} positive / {} negative".format(
                    n_pos_final, n_neg_final))
            if n_pos_final < 10 or n_neg_final < 10:
                raise RuntimeError(
                    "Too few training samples after extraction ({} positive, "
                    "{} negative). Check that the wetlands/land-use layers "
                    "overlap the DEM extent.".format(n_pos_final, n_neg_final))

            messages.addMessage("Training Random Forest classifier "
                                 "({} trees)...".format(n_estimators))
            rf = RandomForestClassifier(
                n_estimators=n_estimators,
                max_depth=None if max_depth <= 0 else max_depth,
                random_state=42,
                n_jobs=-1,
                class_weight="balanced")
            rf.fit(X, y)

            for name, imp in sorted(zip(predictor_names, rf.feature_importances_),
                                     key=lambda t: -t[1]):
                messages.addMessage("  predictor importance - {}: {:.3f}".format(name, imp))

            classifier_folder = _ensure_dir(os.path.join(predictor_folder, "classifier"))
            model_path = os.path.join(classifier_folder, "wetland_rf_model.pkl")
            with open(model_path, "wb") as f:
                pickle.dump({"model": rf, "predictor_names": predictor_names}, f)
            messages.addMessage("Saved trained model to: {}".format(model_path))

            messages.addMessage("Scoring full raster extent...")
            ref = {
                "lower_left": arcpy.Point(dem.extent.XMin, dem.extent.YMin),
                "ncols": dem.width,
                "nrows": dem.height
            }

            stack = []
            combined_nodata = np.zeros((ref["nrows"], ref["ncols"]), dtype=bool)
            for p in predictor_paths:
                a, m = _raster_to_full_array(p, ref)
                stack.append(a)
                combined_nodata |= m

            X_full = np.stack(stack, axis=-1).reshape(-1, len(predictor_paths))
            valid_mask = ~combined_nodata.reshape(-1)

            prob_flat = np.full(X_full.shape[0], -1.0, dtype=np.float64)
            if valid_mask.any():
                probs = rf.predict_proba(X_full[valid_mask])
                class1_idx = list(rf.classes_).index(1)
                prob_flat[valid_mask] = probs[:, class1_idx]

            prob_arr = prob_flat.reshape(ref["nrows"], ref["ncols"])

            out_raster_temp = arcpy.NumPyArrayToRaster(
                prob_arr, ref["lower_left"], cellsize, cellsize, value_to_nodata=-1.0)

            out_prob = os.path.join(out_ws, out_name)
            out_raster_temp.save(out_prob)
            arcpy.management.DefineProjection(out_prob, dem.spatialReference)

            messages.addMessage("Wetland probability raster created: {}".format(out_prob))

        except Exception as e:
            messages.addErrorMessage("Unhandled error: {}".format(str(e)))
            messages.addErrorMessage(traceback.format_exc())
            raise


# ---------------------------------------------------------------------------
# Tool 2 - Threshold Sensitivity Analysis
# ---------------------------------------------------------------------------

def _sweep(prob_vals, truth_vals, thresholds, mode):
    """
    mode = "fp": flag if prob <= threshold; "positive" (flagged-correctly)
           means truth == 0 (confirmed not-wetland).
    mode = "fn": flag if prob >= threshold; "positive" (flagged-correctly)
           means truth == 1 (confirmed wetland).
    Returns a list of dicts with threshold, tp/fp/fn/tn, precision, recall,
    f1, fpr, tpr, pct_of_zone_flagged.
    """
    n = prob_vals.shape[0]
    rows = []
    for thr in thresholds:
        if mode == "fp":
            flagged = prob_vals <= thr
            actual_positive = (truth_vals == 0)
        else:
            flagged = prob_vals >= thr
            actual_positive = (truth_vals == 1)

        tp = int(np.sum(flagged & actual_positive))
        fp = int(np.sum(flagged & ~actual_positive))
        fn = int(np.sum(~flagged & actual_positive))
        tn = int(np.sum(~flagged & ~actual_positive))

        precision = (tp / (tp + fp)) if (tp + fp) > 0 else float("nan")
        recall = (tp / (tp + fn)) if (tp + fn) > 0 else float("nan")
        fpr = (fp / (fp + tn)) if (fp + tn) > 0 else float("nan")
        f1 = (2 * precision * recall / (precision + recall)
              if (precision == precision and recall == recall and (precision + recall) > 0)
              else float("nan"))
        pct_flagged = 100.0 * np.sum(flagged) / n if n else float("nan")

        rows.append({
            "threshold": round(float(thr), 4),
            "tp": tp, "fp": fp, "fn": fn, "tn": tn,
            "precision": None if precision != precision else round(precision, 4),
            "recall": None if recall != recall else round(recall, 4),
            "fpr": None if fpr != fpr else round(fpr, 4),
            "f1": None if f1 != f1 else round(f1, 4),
            "pct_of_zone_flagged": round(pct_flagged, 2),
        })
    return rows


def _best_f1_row(rows):
    valid = [r for r in rows if r["f1"] is not None]
    if not valid:
        return None
    return max(valid, key=lambda r: r["f1"])


def _roc_auc(rows):
    """
    Compute AUC via trapezoidal integration over the swept (fpr, tpr) points,
    anchored at (0,0) and (1,1) so the curve always spans the full unit
    square regardless of grid coarseness. Returns (auc, sorted_fpr, sorted_tpr).
    """
    points = [(r["fpr"], r["recall"]) for r in rows
              if r["fpr"] is not None and r["recall"] is not None]
    points.append((0.0, 0.0))
    points.append((1.0, 1.0))
    points = sorted(set(points), key=lambda p: (p[0], p[1]))

    fpr_arr = np.array([p[0] for p in points])
    tpr_arr = np.array([p[1] for p in points])
    auc = float(np.trapz(tpr_arr, fpr_arr))
    return auc, fpr_arr, tpr_arr


def _write_csv(rows, path):
    fieldnames = ["threshold", "tp", "fp", "fn", "tn", "precision",
                  "recall", "fpr", "f1", "pct_of_zone_flagged"]
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def _plot_sweep(ax, rows, best_row, title):
    thresholds = [r["threshold"] for r in rows]
    precision = [r["precision"] for r in rows]
    recall = [r["recall"] for r in rows]
    f1 = [r["f1"] for r in rows]

    ax.plot(thresholds, precision, label="Precision", color="#1f77b4")
    ax.plot(thresholds, recall, label="Recall", color="#ff7f0e")
    ax.plot(thresholds, f1, label="F1", color="#2ca02c", linewidth=2)

    if best_row is not None:
        ax.axvline(best_row["threshold"], color="gray", linestyle="--", linewidth=1)
        ax.plot(best_row["threshold"], best_row["f1"], "o", color="#2ca02c", markersize=7)
        ax.annotate(
            "best F1 @ {}".format(best_row["threshold"]),
            xy=(best_row["threshold"], best_row["f1"]),
            xytext=(6, 6), textcoords="offset points", fontsize=8)

    ax.set_title(title)
    ax.set_xlabel("threshold")
    ax.set_ylabel("score")
    ax.set_ylim(-0.02, 1.02)
    ax.legend(loc="lower left", fontsize=8)
    ax.grid(alpha=0.3)


def _plot_roc(ax, fpr_arr, tpr_arr, auc, title):
    ax.plot(fpr_arr, tpr_arr, color="#d62728", linewidth=2, label="ROC")
    ax.plot([0, 1], [0, 1], color="gray", linestyle="--", linewidth=1, label="chance")
    ax.set_title("{} (AUC = {:.3f})".format(title, auc))
    ax.set_xlabel("false positive rate")
    ax.set_ylabel("true positive rate")
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.02, 1.02)
    ax.legend(loc="lower right", fontsize=8)
    ax.grid(alpha=0.3)


class Tool2_Threshold_Sensitivity_Analysis(object):
    def __init__(self):
        self.label = "2 - Threshold Sensitivity Analysis"
        self.description = ("Sweep candidate FP/FN threshold values directly against "
                             "the probability raster and ground truth, with AUC-ROC, "
                             "and recommend a best-F1 threshold for each, with charts "
                             "and CSV sweeps. Run this BEFORE Tool 3 to pick thresholds.")

    def getParameterInfo(self):
        p_prob = arcpy.Parameter(
            displayName="Wetland Probability Raster", name="in_prob",
            datatype="Raster Layer", parameterType="Required", direction="Input")

        p_old = arcpy.Parameter(
            displayName="Old Wetlands", name="in_old",
            datatype="Feature Layer", parameterType="Required", direction="Input")
        p_old.filter.list = ["Polygon"]

        p_new = arcpy.Parameter(
            displayName="New Wetlands (Ground Truth)", name="in_new",
            datatype="Feature Layer", parameterType="Required", direction="Input")
        p_new.filter.list = ["Polygon"]

        p_buffer = arcpy.Parameter(
            displayName="FN Zone Buffer Distance (m)", name="buffer_dist",
            datatype="Double", parameterType="Required", direction="Input")
        p_buffer.value = 50

        p_step = arcpy.Parameter(
            displayName="Threshold Step Size (0-1)", name="step_size",
            datatype="Double", parameterType="Required", direction="Input")
        p_step.value = 0.02

        p_out_folder = arcpy.Parameter(
            displayName="Output Folder (for CSVs, JSON summary, and chart)",
            name="out_folder", datatype="Folder",
            parameterType="Required", direction="Input")

        return [p_prob, p_old, p_new, p_buffer, p_step, p_out_folder]

    def execute(self, parameters, messages):
        try:
            from arcpy.sa import Raster

            arcpy.CheckOutExtension("Spatial")
            arcpy.env.overwriteOutput = True

            in_prob = parameters[0].valueAsText
            in_old = parameters[1].valueAsText
            in_new = parameters[2].valueAsText
            buffer_dist = float(parameters[3].value)
            step_size = float(parameters[4].value)
            out_folder = parameters[5].valueAsText

            scratch_folder = _ensure_dir(os.path.join(out_folder, "scratch"))

            prob_r = Raster(in_prob)
            cellsize = prob_r.meanCellWidth
            arcpy.env.snapRaster = prob_r
            arcpy.env.cellSize = cellsize
            arcpy.env.extent = prob_r.extent
            arcpy.env.outputCoordinateSystem = prob_r

            messages.addMessage("Rasterizing Old Wetlands, New Wetlands, and buffer zone...")

            old_bin_path = os.path.join(scratch_folder, "old_bin.tif")
            _binary_presence_raster(in_old, cellsize, old_bin_path)

            new_bin_path = os.path.join(scratch_folder, "new_bin.tif")
            _binary_presence_raster(in_new, cellsize, new_bin_path)

            buffer_fc = os.path.join(scratch_folder, "old_buffer.shp")
            arcpy.analysis.Buffer(in_old, buffer_fc, "{} Meters".format(buffer_dist))
            buffer_bin_path = os.path.join(scratch_folder, "buffer_bin.tif")
            _binary_presence_raster(buffer_fc, cellsize, buffer_bin_path)

            ref = {
                "lower_left": arcpy.Point(prob_r.extent.XMin, prob_r.extent.YMin),
                "ncols": prob_r.width,
                "nrows": prob_r.height
            }

            messages.addMessage("Reading aligned arrays...")
            prob_arr, prob_nodata = _raster_to_full_array(in_prob, ref)
            old_arr, _ = _raster_to_full_array(old_bin_path, ref)
            new_arr, _ = _raster_to_full_array(new_bin_path, ref)
            buffer_arr, _ = _raster_to_full_array(buffer_bin_path, ref)

            valid = ~prob_nodata
            fp_zone_mask = (old_arr == 1) & valid
            fn_zone_mask = (old_arr == 0) & (buffer_arr == 1) & valid

            n_fp_zone = int(fp_zone_mask.sum())
            n_fn_zone = int(fn_zone_mask.sum())
            messages.addMessage("FP zone (inside old wetlands): {} pixels".format(n_fp_zone))
            messages.addMessage("FN zone (buffer, outside old wetlands): {} pixels".format(n_fn_zone))

            if n_fp_zone == 0 or n_fn_zone == 0:
                raise RuntimeError(
                    "One of the analysis zones has zero valid pixels - check that the "
                    "probability raster, Old Wetlands, and buffer distance all overlap "
                    "the same area.")

            prob_fp = prob_arr[fp_zone_mask]
            truth_fp = new_arr[fp_zone_mask]
            prob_fn = prob_arr[fn_zone_mask]
            truth_fn = new_arr[fn_zone_mask]

            thresholds = np.round(np.arange(0.0, 1.0 + step_size / 2, step_size), 4)
            thresholds = thresholds[thresholds <= 1.0]

            messages.addMessage("Sweeping {} threshold values for each zone...".format(len(thresholds)))
            fp_rows = _sweep(prob_fp, truth_fp, thresholds, mode="fp")
            fn_rows = _sweep(prob_fn, truth_fn, thresholds, mode="fn")

            fp_csv = os.path.join(out_folder, "fp_threshold_sweep.csv")
            fn_csv = os.path.join(out_folder, "fn_threshold_sweep.csv")
            _write_csv(fp_rows, fp_csv)
            _write_csv(fn_rows, fn_csv)

            best_fp = _best_f1_row(fp_rows)
            best_fn = _best_f1_row(fn_rows)

            fp_auc, fp_fpr_arr, fp_tpr_arr = _roc_auc(fp_rows)
            fn_auc, fn_fpr_arr, fn_tpr_arr = _roc_auc(fn_rows)

            summary = {
                "fp_zone_pixel_count": n_fp_zone,
                "fn_zone_pixel_count": n_fn_zone,
                "fp_zone_auc_roc": round(fp_auc, 4),
                "fn_zone_auc_roc": round(fn_auc, 4),
                "recommended_fp_threshold": best_fp,
                "recommended_fn_threshold": best_fn,
            }
            summary_path = os.path.join(out_folder, "threshold_recommendations.json")
            with open(summary_path, "w") as f:
                json.dump(summary, f, indent=2)

            messages.addMessage("FP zone AUC-ROC: {:.4f}  (0.5 = no better than chance, "
                                 "1.0 = perfect separation)".format(fp_auc))
            messages.addMessage("FN zone AUC-ROC: {:.4f}".format(fn_auc))
            messages.addMessage("Recommended fp_threshold (best F1): {}".format(
                best_fp["threshold"] if best_fp else "n/a"))
            if best_fp:
                messages.addMessage("  precision={}, recall={}, f1={}".format(
                    best_fp["precision"], best_fp["recall"], best_fp["f1"]))
            messages.addMessage("Recommended fn_threshold (best F1): {}".format(
                best_fn["threshold"] if best_fn else "n/a"))
            if best_fn:
                messages.addMessage("  precision={}, recall={}, f1={}".format(
                    best_fn["precision"], best_fn["recall"], best_fn["f1"]))

            messages.addMessage("Building chart...")
            fig, axes = plt.subplots(2, 2, figsize=(12, 10))
            _plot_sweep(axes[0][0], fp_rows, best_fp, "FP threshold (inside old wetlands)")
            _plot_sweep(axes[0][1], fn_rows, best_fn, "FN threshold (buffer zone)")
            _plot_roc(axes[1][0], fp_fpr_arr, fp_tpr_arr, fp_auc, "FP zone ROC")
            _plot_roc(axes[1][1], fn_fpr_arr, fn_tpr_arr, fn_auc, "FN zone ROC")
            fig.tight_layout()
            chart_path = os.path.join(out_folder, "threshold_sensitivity.png")
            fig.savefig(chart_path, dpi=150)
            plt.close(fig)

            messages.addMessage("CSV sweeps: {}".format(fp_csv))
            messages.addMessage("            {}".format(fn_csv))
            messages.addMessage("Recommendation summary: {}".format(summary_path))
            messages.addMessage("Chart: {}".format(chart_path))

        except Exception as e:
            messages.addErrorMessage("Unhandled error: {}".format(str(e)))
            messages.addErrorMessage(traceback.format_exc())
            raise


# ---------------------------------------------------------------------------
# Tool 3 - Flag FP/FN Areas
# ---------------------------------------------------------------------------

class Tool3_Flag_FP_FN_Areas(object):
    def __init__(self):
        self.label = "3 - Flag FP-FN Areas"
        self.description = ("Flag false positives and false negatives using the "
                             "probability raster. Run Tool 2 first to pick thresholds.")

    def getParameterInfo(self):
        p_old = arcpy.Parameter(
            displayName="Old Wetlands", name="in_old_wetlands",
            datatype="Feature Layer", parameterType="Required", direction="Input")
        p_old.filter.list = ["Polygon"]

        p_prob = arcpy.Parameter(
            displayName="Wetland Probability Raster", name="in_prob_raster",
            datatype="Raster Layer", parameterType="Required", direction="Input")

        p_buffer = arcpy.Parameter(
            displayName="Buffer Distance (m)", name="buffer_dist",
            datatype="Double", parameterType="Required", direction="Input")
        p_buffer.value = 50

        p_fp_thr = arcpy.Parameter(
            displayName="FP Probability Threshold", name="fp_threshold",
            datatype="Double", parameterType="Required", direction="Input")
        p_fp_thr.value = 0.3

        p_fn_thr = arcpy.Parameter(
            displayName="FN Probability Threshold", name="fn_threshold",
            datatype="Double", parameterType="Required", direction="Input")
        p_fn_thr.value = 0.7

        p_out_ws = arcpy.Parameter(
            displayName="Output Workspace (Folder or GDB)", name="out_workspace",
            datatype="Workspace", parameterType="Required", direction="Input")

        return [p_old, p_prob, p_buffer, p_fp_thr, p_fn_thr, p_out_ws]

    def execute(self, parameters, messages):
        try:
            from arcpy.sa import Con, Raster, SetNull

            arcpy.CheckOutExtension("Spatial")
            arcpy.env.overwriteOutput = True

            in_old = parameters[0].valueAsText
            in_prob = parameters[1].valueAsText
            buffer_dist = float(parameters[2].value)
            fp_thr = float(parameters[3].value)
            fn_thr = float(parameters[4].value)
            out_ws = parameters[5].valueAsText

            arcpy.env.workspace = out_ws
            arcpy.env.scratchWorkspace = out_ws

            prob_r = Raster(in_prob)
            cellsize = prob_r.meanCellWidth
            arcpy.env.snapRaster = prob_r
            arcpy.env.cellSize = cellsize
            arcpy.env.extent = prob_r.extent

            fp_folder = _predictor_folder(out_ws, "fpfn")

            old_r = os.path.join(fp_folder, "oldwet_r.tif")
            arcpy.conversion.PolygonToRaster(
                in_old, arcpy.Describe(in_old).OIDFieldName, old_r,
                "CELL_CENTER", "", cellsize)
            oldwet = Raster(old_r)

            buffer_fc = os.path.join(fp_folder, "oldwet_buffer.shp")
            arcpy.analysis.Buffer(in_old, buffer_fc, "{} Meters".format(buffer_dist))

            buffer_r = os.path.join(fp_folder, "buffer_r.tif")
            arcpy.conversion.PolygonToRaster(
                buffer_fc, arcpy.Describe(buffer_fc).OIDFieldName, buffer_r,
                "CELL_CENTER", "", cellsize)
            buffer_ras = Raster(buffer_r)

            # These 0/1 rasters are still saved in full for visualization - you
            # can see where inside old wetlands scored fine (0) vs flagged (1).
            #
            # Con() with only {0,1} as possible values gets stored as a 1-bit
            # raster. TIFF and Esri GRID both handle 1-bit fine, but the File
            # Geodatabase raster format (FGDBR) has a long-standing bug where it
            # can't reliably store 1-bit/2-bit rasters (ERROR 010240). So we save
            # to a TIFF first, then CopyRaster with an explicit pixel_type to
            # force it to 8-bit before it lands in whatever out_ws actually is -
            # this works identically whether out_ws is a folder or a gdb.
            fp_flag = Con((oldwet > 0) & (prob_r <= fp_thr), 1, 0)
            fp_flag_temp = os.path.join(fp_folder, "fp_flag_temp.tif")
            fp_flag.save(fp_flag_temp)
            fp_path = os.path.join(out_ws, "FP_flag")
            # CopyRaster doesn't reliably honor arcpy.env.overwriteOutput for
            # raster datasets already sitting in a File Geodatabase (particularly
            # once one has an attribute table attached), so delete explicitly.
            if arcpy.Exists(fp_path):
                arcpy.management.Delete(fp_path)
            arcpy.management.CopyRaster(fp_flag_temp, fp_path, pixel_type="8_BIT_UNSIGNED")

            fn_flag = Con(arcpy.sa.IsNull(oldwet) & (buffer_ras > 0) & (prob_r >= fn_thr), 1, 0)
            fn_flag_temp = os.path.join(fp_folder, "fn_flag_temp.tif")
            fn_flag.save(fn_flag_temp)
            fn_path = os.path.join(out_ws, "FN_flag")
            if arcpy.Exists(fn_path):
                arcpy.management.Delete(fn_path)
            arcpy.management.CopyRaster(fn_flag_temp, fn_path, pixel_type="8_BIT_UNSIGNED")

            # For the polygon output (and anything downstream that sums its area,
            # like Tool 4), mask the non-flagged cells to NoData first - otherwise
            # RasterToPolygon vectorizes every distinct value, including the large
            # "0 = not flagged" background, and the polygon feature class ends up
            # covering the whole old-wetlands/buffer-zone footprint instead of just
            # the actual flagged sliver.
            fp_flag_only = SetNull(fp_flag == 0, fp_flag)
            fn_flag_only = SetNull(fn_flag == 0, fn_flag)

            fp_flag_only_path = os.path.join(fp_folder, "fp_flag_only.tif")
            fn_flag_only_path = os.path.join(fp_folder, "fn_flag_only.tif")
            fp_flag_only.save(fp_flag_only_path)
            fn_flag_only.save(fn_flag_only_path)

            fp_poly = os.path.join(out_ws, "FP_polygons")
            fn_poly = os.path.join(out_ws, "FN_polygons")

            for p in (fp_poly, fn_poly):
                if arcpy.Exists(p):
                    arcpy.management.Delete(p)

            arcpy.conversion.RasterToPolygon(fp_flag_only_path, fp_poly, "SIMPLIFY", "VALUE")
            arcpy.conversion.RasterToPolygon(fn_flag_only_path, fn_poly, "SIMPLIFY", "VALUE")

            messages.addMessage("FP polygons: {}".format(fp_poly))
            messages.addMessage("FN polygons: {}".format(fn_poly))

        except Exception as e:
            messages.addErrorMessage("Unhandled error: {}".format(str(e)))
            messages.addErrorMessage(traceback.format_exc())
            raise


# ---------------------------------------------------------------------------
# Tool 4 - Compare to New Wetlands
# ---------------------------------------------------------------------------

class Tool4_Compare_FP_FN_to_New_Wetlands(object):
    def __init__(self):
        self.label = "4 - Compare FP-FN to New Wetlands"
        self.description = ("Compute a full old-vs-new wetlands confusion matrix "
                             "(producer's/user's accuracy, F1, IoU, optional overall "
                             "accuracy + kappa) plus FP/FN flag precision and recall.")

    def getParameterInfo(self):
        p_old = arcpy.Parameter(
            displayName="Old Wetlands", name="in_old",
            datatype="Feature Layer", parameterType="Required", direction="Input")
        p_old.filter.list = ["Polygon"]

        p_new = arcpy.Parameter(
            displayName="New Wetlands (Ground Truth)", name="in_newwet",
            datatype="Feature Layer", parameterType="Required", direction="Input")
        p_new.filter.list = ["Polygon"]

        p_fp = arcpy.Parameter(
            displayName="FP Polygons", name="in_fp",
            datatype="Feature Layer", parameterType="Required", direction="Input")
        p_fp.filter.list = ["Polygon"]

        p_fn = arcpy.Parameter(
            displayName="FN Polygons", name="in_fn",
            datatype="Feature Layer", parameterType="Required", direction="Input")
        p_fn.filter.list = ["Polygon"]

        p_boundary = arcpy.Parameter(
            displayName="Study Area Boundary (optional - required for "
                         "Overall Accuracy and Kappa)",
            name="in_boundary", datatype="Feature Layer",
            parameterType="Optional", direction="Input")
        p_boundary.filter.list = ["Polygon"]

        p_report = arcpy.Parameter(
            displayName="Output JSON Report", name="out_report",
            datatype="File", parameterType="Required", direction="Output")

        return [p_old, p_new, p_fp, p_fn, p_boundary, p_report]

    def execute(self, parameters, messages):
        try:
            arcpy.env.overwriteOutput = True

            in_old = parameters[0].valueAsText
            in_new = parameters[1].valueAsText
            in_fp = parameters[2].valueAsText
            in_fn = parameters[3].valueAsText
            in_boundary = parameters[4].valueAsText
            out_report = parameters[5].valueAsText

            for scratch in ["in_memory/tp_int", "in_memory/fp_int", "in_memory/fn_int"]:
                if arcpy.Exists(scratch):
                    arcpy.management.Delete(scratch)

            def sum_area(fc):
                total = 0.0
                with arcpy.da.SearchCursor(fc, ["SHAPE@AREA"]) as cur:
                    for row in cur:
                        total += row[0]
                return total

            def pct(numerator, denominator):
                return round(100.0 * numerator / denominator, 2) if denominator else None

            old_total = sum_area(in_old)
            new_total = sum_area(in_new)

            tp_fc = arcpy.analysis.Intersect([in_old, in_new], "in_memory/tp_int")
            tp_area = sum_area(tp_fc)

            commission_error_area = old_total - tp_area
            omission_error_area = new_total - tp_area

            precision = tp_area / (tp_area + commission_error_area) if (tp_area + commission_error_area) else None
            recall = tp_area / (tp_area + omission_error_area) if (tp_area + omission_error_area) else None
            f1 = (2 * precision * recall / (precision + recall)) if (precision and recall) else None
            iou_denom = tp_area + commission_error_area + omission_error_area
            iou = tp_area / iou_denom if iou_denom else None

            confusion_matrix = {
                "old_wetlands_total_area": round(old_total, 1),
                "new_wetlands_total_area": round(new_total, 1),
                "agreement_area_TP": round(tp_area, 1),
                "commission_error_area": round(commission_error_area, 1),
                "omission_error_area": round(omission_error_area, 1),
                "users_accuracy_precision_pct": round(100 * precision, 2) if precision is not None else None,
                "producers_accuracy_recall_pct": round(100 * recall, 2) if recall is not None else None,
                "f1_pct": round(100 * f1, 2) if f1 is not None else None,
                "iou_jaccard_pct": round(100 * iou, 2) if iou is not None else None,
            }

            if in_boundary:
                total_area = sum_area(in_boundary)
                tn_area = total_area - tp_area - commission_error_area - omission_error_area
                overall_acc = (tp_area + tn_area) / total_area if total_area else None

                row_wetland = tp_area + commission_error_area
                row_upland = total_area - row_wetland
                col_wetland = tp_area + omission_error_area
                col_upland = total_area - col_wetland
                pe = ((row_wetland * col_wetland) + (row_upland * col_upland)) / (total_area ** 2) if total_area else None
                kappa = ((overall_acc - pe) / (1 - pe)) if (overall_acc is not None and pe is not None and pe != 1) else None

                confusion_matrix["true_negative_area"] = round(tn_area, 1)
                confusion_matrix["study_area_total"] = round(total_area, 1)
                confusion_matrix["overall_accuracy_pct"] = round(100 * overall_acc, 2) if overall_acc is not None else None
                confusion_matrix["kappa"] = round(kappa, 3) if kappa is not None else None
            else:
                messages.addWarningMessage(
                    "No study area boundary supplied - skipping Overall Accuracy "
                    "and Kappa (they require the true-negative area).")

            fp_int = arcpy.analysis.Intersect([in_fp, in_new], "in_memory/fp_int")
            fn_int = arcpy.analysis.Intersect([in_fn, in_new], "in_memory/fn_int")

            fp_total = sum_area(in_fp)
            fp_wrongly_flagged = sum_area(fp_int)
            fp_correctly_flagged = fp_total - fp_wrongly_flagged

            fn_total = sum_area(in_fn)
            fn_correctly_flagged = sum_area(fn_int)

            flag_performance = {
                "FP_flag_total_area": round(fp_total, 1),
                "FP_flag_precision_pct": pct(fp_correctly_flagged, fp_total),
                "FP_flag_recall_pct": pct(fp_correctly_flagged, commission_error_area),
                "FN_flag_total_area": round(fn_total, 1),
                "FN_flag_precision_pct": pct(fn_correctly_flagged, fn_total),
                "FN_flag_recall_pct": pct(fn_correctly_flagged, omission_error_area),
            }

            review_workload = {
                "pct_of_old_wetlands_flagged_for_removal": pct(fp_total, old_total),
                "pct_of_omission_error_flagged_for_addition": pct(fn_total, omission_error_area),
            }

            report = {
                "confusion_matrix": confusion_matrix,
                "flag_performance": flag_performance,
                "review_workload": review_workload,
            }

            with open(out_report, "w") as f:
                json.dump(report, f, indent=2)

            messages.addMessage("Report written to: {}".format(out_report))
            messages.addMessage(json.dumps(report, indent=2))

        except Exception as e:
            messages.addErrorMessage("Unhandled error: {}".format(str(e)))
            messages.addErrorMessage(traceback.format_exc())
            raise
