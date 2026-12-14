// Route map + elevation profile for the result page.
// Data comes from the JSON blob the server renders into #ride-data:
//   track.rows = [[x, elevation_m, lat, lon], ...]  (x = km, or minutes if
//   distance is unknown; see track.x_unit), plus stops from the metrics.
(function () {
  "use strict";

  var data = JSON.parse(document.getElementById("ride-data").textContent);
  window.RIDE_DATA = data; // shared with share.js
  var track = data.track;
  if (!track) return;
  var rows = track.rows;

  var ACCENT = "#d64545";
  var TEXT_2 = "#666666";
  var GRID = "#ececec";
  var SURFACE = "#ffffff";
  var INK = "#191919";
  var SVG_NS = "http://www.w3.org/2000/svg";

  function stopLabel(stop) {
    return Math.round(stop.duration_min) + " min stop" + (stop.at_high_point ? " at the top" : "");
  }

  // ---------------------------------------------------------------- map
  var mapMarker = null;
  var map = null;
  var mapEl = document.getElementById("map");
  if (track.has_route && window.L && mapEl) {
    var latlngs = rows.filter(function (r) { return r[2] !== null; })
                      .map(function (r) { return [r[2], r[3]]; });
    map = L.map(mapEl, { scrollWheelZoom: false });
    L.tileLayer("https://tile.openstreetmap.org/{z}/{x}/{y}.png", {
      maxZoom: 19,
      attribution: '&copy; <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a> contributors',
    }).addTo(map);
    var line = L.polyline(latlngs, { color: ACCENT, weight: 3, opacity: 0.9, lineJoin: "round" }).addTo(map);
    map.fitBounds(line.getBounds(), { padding: [24, 24] });

    // Start = filled, finish = hollow, so they differ without relying on color.
    L.circleMarker(latlngs[0], { radius: 6, color: SURFACE, weight: 2, fillColor: INK, fillOpacity: 1 })
      .bindTooltip("Start").addTo(map);
    L.circleMarker(latlngs[latlngs.length - 1], { radius: 6, color: INK, weight: 2, fillColor: SURFACE, fillOpacity: 1 })
      .bindTooltip("Finish").addTo(map);
    data.stops.forEach(function (stop) {
      if (stop.lat == null) return;
      var marker = L.circleMarker([stop.lat, stop.lon], { radius: 7, color: SURFACE, weight: 2, fillColor: INK, fillOpacity: 0.9 });
      // Long stops (the café) are labeled; shorter ones on hover only.
      marker.bindTooltip(stopLabel(stop), { permanent: stop.duration_min >= 10, direction: "top", offset: [0, -6] });
      marker.addTo(map);
    });
    mapMarker = L.circleMarker(latlngs[0], { radius: 6, color: SURFACE, weight: 2, fillColor: ACCENT, fillOpacity: 1, interactive: false });
  }

  function showOnMap(row) {
    if (!mapMarker || row[2] === null) return;
    mapMarker.setLatLng([row[2], row[3]]);
    if (!map.hasLayer(mapMarker)) mapMarker.addTo(map);
  }

  function hideOnMap() {
    if (mapMarker && map.hasLayer(mapMarker)) map.removeLayer(mapMarker);
  }

  // ---------------------------------------------------- elevation profile
  var profileEl = document.getElementById("profile");
  var tip = document.getElementById("chart-tip");
  if (!track.has_elevation || !profileEl) return;
  var points = rows.filter(function (r) { return r[0] !== null && r[1] !== null; });
  if (points.length < 2) return;

  function niceTicks(min, max, count) {
    var span = max - min || 1;
    var raw = span / count;
    var mag = Math.pow(10, Math.floor(Math.log10(raw)));
    var step = [1, 2, 2.5, 5, 10].map(function (m) { return m * mag; })
                                  .find(function (s) { return s >= raw; });
    var ticks = [];
    for (var v = Math.floor(min / step) * step; v <= max + step * 0.5; v += step) {
      ticks.push(Math.round(v * 1000) / 1000);
      if (v >= max) break;
    }
    return ticks;
  }

  function fmt(n) { return Math.round(n).toLocaleString(); }

  function el(name, attrs, parent) {
    var node = document.createElementNS(SVG_NS, name);
    Object.keys(attrs).forEach(function (k) { node.setAttribute(k, attrs[k]); });
    if (parent) parent.appendChild(node);
    return node;
  }

  function text(parent, x, y, content, attrs) {
    var t = el("text", Object.assign({ x: x, y: y, fill: TEXT_2, "font-size": 11 }, attrs || {}), parent);
    t.textContent = content;
    return t;
  }

  var unit = track.x_unit === "km" ? "km" : "min";

  function draw() {
    var old = profileEl.querySelector("svg");
    if (old) old.remove();

    var W = profileEl.clientWidth - 16;
    var H = 180;
    var m = { top: 24, right: 14, bottom: 26, left: 46 };
    var plotW = W - m.left - m.right;
    var plotH = H - m.top - m.bottom;

    var xMin = points[0][0], xMax = points[points.length - 1][0];
    var elevs = points.map(function (p) { return p[1]; });
    var yTicks = niceTicks(Math.min.apply(null, elevs), Math.max.apply(null, elevs), 3);
    var yLo = yTicks[0], yHi = yTicks[yTicks.length - 1];
    var sx = function (v) { return m.left + (v - xMin) / ((xMax - xMin) || 1) * plotW; };
    var sy = function (v) { return m.top + (1 - (v - yLo) / ((yHi - yLo) || 1)) * plotH; };

    var low = Math.round(Math.min.apply(null, elevs)), high = Math.round(Math.max.apply(null, elevs));
    var svg = el("svg", {
      width: W, height: H, viewBox: "0 0 " + W + " " + H, tabindex: 0, role: "img",
      "aria-label": "Elevation profile from " + fmt(low) + " m to a high of " + fmt(high) + " m over " +
        xMax.toFixed(1) + " " + unit + ". Use the arrow keys to read values.",
    });

    // Recessive grid + y labels
    yTicks.forEach(function (t) {
      el("line", { x1: m.left, x2: W - m.right, y1: sy(t), y2: sy(t), stroke: GRID, "stroke-width": 1 }, svg);
      text(svg, m.left - 6, sy(t) + 4, fmt(t) + " m", { "text-anchor": "end" });
    });
    niceTicks(xMin, xMax, Math.max(2, Math.floor(plotW / 90))).forEach(function (t, i, all) {
      if (t > xMax) return;
      var label = (Math.round(t * 10) / 10) + (i === all.length - 1 || t + (all[1] - all[0]) > xMax ? " " + unit : "");
      text(svg, sx(t), H - 8, label, { "text-anchor": "middle" });
    });

    // Area wash + 2px line
    var line = points.map(function (p, i) { return (i ? "L" : "M") + sx(p[0]).toFixed(1) + "," + sy(p[1]).toFixed(1); }).join("");
    el("path", { d: line + "L" + sx(xMax) + "," + sy(yLo) + "L" + sx(xMin) + "," + sy(yLo) + "Z", fill: ACCENT, "fill-opacity": 0.1 }, svg);
    el("path", { d: line, fill: "none", stroke: ACCENT, "stroke-width": 2, "stroke-linejoin": "round", "stroke-linecap": "round" }, svg);

    // Stops as dashed reference lines, labeled sparingly (no overlapping labels)
    var lastLabelX = -Infinity;
    data.stops.forEach(function (stop) {
      var x = unit === "km" ? stop.distance_km : stop.elapsed_min;
      if (x == null || x < xMin || x > xMax) return;
      var px = sx(x);
      el("line", { x1: px, x2: px, y1: m.top, y2: H - m.bottom, stroke: TEXT_2, "stroke-width": 1.5, "stroke-dasharray": "6 4" }, svg);
      if (px - lastLabelX > 90) {
        var anchor = px < m.left + 50 ? "start" : px > W - m.right - 50 ? "end" : "middle";
        text(svg, px, m.top - 8, stopLabel(stop), { "text-anchor": anchor, fill: "#1a1a1a" });
        lastLabelX = px;
      }
    });

    // Hover layer: crosshair snaps to the nearest sample
    var cross = el("line", { y1: m.top, y2: H - m.bottom, stroke: "#999", "stroke-width": 1, visibility: "hidden" }, svg);
    var dot = el("circle", { r: 4, fill: ACCENT, stroke: SURFACE, "stroke-width": 2, visibility: "hidden" }, svg);
    var hit = el("rect", { x: m.left, y: 0, width: plotW, height: H, fill: "transparent" }, svg);
    var current = -1;

    function nearest(xVal) {
      var lo = 0, hi = points.length - 1;
      while (hi - lo > 1) {
        var mid = (lo + hi) >> 1;
        if (points[mid][0] < xVal) lo = mid; else hi = mid;
      }
      return xVal - points[lo][0] < points[hi][0] - xVal ? lo : hi;
    }

    function show(i) {
      current = i;
      var p = points[i], px = sx(p[0]), py = sy(p[1]);
      cross.setAttribute("x1", px); cross.setAttribute("x2", px); cross.setAttribute("visibility", "visible");
      dot.setAttribute("cx", px); dot.setAttribute("cy", py); dot.setAttribute("visibility", "visible");

      tip.textContent = "";
      var strong = document.createElement("strong");
      strong.textContent = fmt(p[1]) + " m";
      var sub = document.createElement("span");
      sub.textContent = unit === "km" ? "  km " + p[0].toFixed(1) : "  minute " + Math.round(p[0]);
      tip.appendChild(strong); tip.appendChild(sub);
      tip.style.display = "block";
      var left = px + 8 + 12;
      if (left + tip.offsetWidth > profileEl.clientWidth) left = px + 8 - 12 - tip.offsetWidth;
      tip.style.left = left + "px";
      tip.style.top = Math.max(0, py - 40) + "px";
      showOnMap(p);
    }

    function hide() {
      current = -1;
      cross.setAttribute("visibility", "hidden");
      dot.setAttribute("visibility", "hidden");
      tip.style.display = "none";
      hideOnMap();
    }

    hit.addEventListener("pointermove", function (e) {
      var box = svg.getBoundingClientRect();
      var xVal = xMin + (e.clientX - box.left - m.left) / plotW * (xMax - xMin);
      show(nearest(xVal));
    });
    hit.addEventListener("pointerleave", hide);
    svg.addEventListener("blur", hide);
    svg.addEventListener("keydown", function (e) {
      var step = Math.max(1, Math.round(points.length / 50));
      if (e.key === "ArrowRight" || e.key === "ArrowLeft") {
        e.preventDefault();
        var i = current < 0 ? 0 : current + (e.key === "ArrowRight" ? step : -step);
        show(Math.min(points.length - 1, Math.max(0, i)));
      } else if (e.key === "Escape") {
        hide();
      }
    });

    profileEl.appendChild(svg);
  }

  draw();
  var resizeTimer;
  window.addEventListener("resize", function () {
    clearTimeout(resizeTimer);
    resizeTimer = setTimeout(draw, 150);
  });
})();
