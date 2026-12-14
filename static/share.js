// Share image: a 1080x1920 (Instagram Story) card drawn on a canvas in the
// browser. Nothing is uploaded; the rider downloads or shares the PNG.
//
// Privacy: by default the first and last 300 m of the route are cut off
// the drawing, so the image doesn't point at the rider's front door.
(function () {
  "use strict";

  var data = window.RIDE_DATA || JSON.parse(document.getElementById("ride-data").textContent);
  var canvas = document.getElementById("share-canvas");
  var openBtn = document.getElementById("share-open");
  if (!canvas || !openBtn) return;

  var ctx = canvas.getContext("2d");
  var preview = document.getElementById("share-preview");
  var privacy = document.getElementById("share-privacy");
  var downloadBtn = document.getElementById("share-download");
  var nativeBtn = document.getElementById("share-native");

  var W = 1080, H = 1920, PAD = 80;
  var BG = "#141414", ACCENT = "#e25555", TEXT = "#f2f2f2", TEXT_2 = "#9c9c9c";
  var FONT = '-apple-system, "Segoe UI", Roboto, Helvetica, Arial, sans-serif';
  var TRIM_KM = 0.3;

  var track = data.track;
  var rows = track ? track.rows : [];

  function font(size, weight) { return (weight || 400) + " " + size + "px " + FONT; }

  function formatDuration(min) {
    var h = Math.floor(min / 60), m = Math.round(min % 60);
    return h ? h + "h " + m + "m" : m + " min";
  }

  function statList() {
    var s = data.stats, out = [];
    if (s.distance_km != null) out.push([s.distance_km.toFixed(1) + " km", "Distance"]);
    if (s.elevation_gain_m != null) out.push([Math.round(s.elevation_gain_m).toLocaleString() + " m", "Climbing"]);
    if (s.moving_time_min != null) out.push([formatDuration(s.moving_time_min), "Moving time"]);
    if (s.avg_speed_kmh != null) out.push([s.avg_speed_kmh.toFixed(1) + " km/h", "Avg speed"]);
    if (s.avg_hr != null) out.push([s.avg_hr + " bpm", "Avg heart rate"]);
    if (s.avg_power_w != null) out.push([s.avg_power_w + " W", "Avg power"]);
    return out.slice(0, 4);
  }

  // Rows inside the privacy zone are dropped. Without distance, cut 3% of
  // samples at each end instead.
  function visibleRows(list) {
    if (!privacy.checked || list.length < 10) return list;
    var kept;
    if (track.x_unit === "km") {
      var total = list[list.length - 1][0];
      kept = list.filter(function (r) { return r[0] >= TRIM_KM && r[0] <= total - TRIM_KM; });
    } else {
      var cut = Math.ceil(list.length * 0.03);
      kept = list.slice(cut, list.length - cut);
    }
    return kept.length >= 2 ? kept : list;
  }

  function drawRoute(box) {
    var pts = visibleRows(rows.filter(function (r) { return r[2] !== null; }));
    if (pts.length < 2) return false;
    var meanLat = pts.reduce(function (a, r) { return a + r[2]; }, 0) / pts.length;
    var k = Math.cos(meanLat * Math.PI / 180);
    var xs = pts.map(function (r) { return r[3] * k; }), ys = pts.map(function (r) { return -r[2]; });
    var minX = Math.min.apply(null, xs), maxX = Math.max.apply(null, xs);
    var minY = Math.min.apply(null, ys), maxY = Math.max.apply(null, ys);
    var scale = Math.min(box.w / ((maxX - minX) || 1e-9), box.h / ((maxY - minY) || 1e-9));
    var offX = box.x + (box.w - (maxX - minX) * scale) / 2;
    var offY = box.y + (box.h - (maxY - minY) * scale) / 2;
    function project(lat, lon) { return [offX + (lon * k - minX) * scale, offY + (-lat - minY) * scale]; }

    ctx.lineJoin = "round"; ctx.lineCap = "round";
    ctx.strokeStyle = ACCENT; ctx.lineWidth = 10;
    ctx.beginPath();
    pts.forEach(function (r, i) { var p = project(r[2], r[3]); i ? ctx.lineTo(p[0], p[1]) : ctx.moveTo(p[0], p[1]); });
    ctx.stroke();

    // Mid-ride stops (the café) as white dots; start/end stops stay hidden.
    data.stops.forEach(function (s) {
      if (s.lat == null || s.position !== "mid-ride" || s.duration_min < 10) return;
      var p = project(s.lat, s.lon);
      ctx.beginPath(); ctx.arc(p[0], p[1], 16, 0, Math.PI * 2);
      ctx.fillStyle = TEXT; ctx.fill();
      ctx.lineWidth = 6; ctx.strokeStyle = BG; ctx.stroke();
    });
    return true;
  }

  function drawElevation(box) {
    var pts = rows.filter(function (r) { return r[0] !== null && r[1] !== null; });
    if (pts.length < 2) return;
    var x0 = pts[0][0], x1 = pts[pts.length - 1][0];
    var e = pts.map(function (r) { return r[1]; });
    var lo = Math.min.apply(null, e), hi = Math.max.apply(null, e);
    var span = Math.max(hi - lo, 50); // keep a flat ride looking flat
    function sx(v) { return box.x + (v - x0) / ((x1 - x0) || 1) * box.w; }
    function sy(v) { return box.y + box.h - (v - lo) / span * box.h; }

    ctx.beginPath();
    pts.forEach(function (r, i) { i ? ctx.lineTo(sx(r[0]), sy(r[1])) : ctx.moveTo(sx(r[0]), sy(r[1])); });
    ctx.lineTo(sx(x1), box.y + box.h); ctx.lineTo(sx(x0), box.y + box.h); ctx.closePath();
    ctx.fillStyle = "rgba(226, 85, 85, 0.22)"; ctx.fill();
    ctx.beginPath();
    pts.forEach(function (r, i) { i ? ctx.lineTo(sx(r[0]), sy(r[1])) : ctx.moveTo(sx(r[0]), sy(r[1])); });
    ctx.strokeStyle = ACCENT; ctx.lineWidth = 4; ctx.stroke();
  }

  function wrap(text, maxWidth, maxLines) {
    var words = text.replace(/\s+/g, " ").trim().split(" ");
    var lines = [], line = "";
    for (var i = 0; i < words.length; i++) {
      var test = line ? line + " " + words[i] : words[i];
      if (ctx.measureText(test).width > maxWidth && line) {
        lines.push(line);
        line = words[i];
        if (lines.length === maxLines) break;
      } else {
        line = test;
      }
    }
    if (lines.length < maxLines && line) lines.push(line);
    if (i < words.length || lines.length > maxLines) {
      lines = lines.slice(0, maxLines);
      var last = lines[maxLines - 1];
      while (ctx.measureText(last + "…").width > maxWidth) last = last.replace(/\s*\S+$/, "");
      lines[maxLines - 1] = last + "…";
    }
    return lines;
  }

  function draw() {
    ctx.fillStyle = BG;
    ctx.fillRect(0, 0, W, H);
    ctx.textBaseline = "alphabetic";

    ctx.fillStyle = TEXT_2; ctx.font = font(30, 600);
    ctx.fillText("SADDLE NOTES", PAD, 120);

    var title = "My ride";
    if (track && track.start_time) {
      title = new Date(track.start_time).toLocaleDateString(undefined, { weekday: "long", day: "numeric", month: "short" });
    }
    ctx.fillStyle = TEXT; ctx.font = font(66, 700);
    ctx.fillText(title, PAD, 200);
    if (data.ride_type) {
      ctx.fillStyle = TEXT_2; ctx.font = font(36);
      ctx.fillText(data.ride_type.split(" (")[0], PAD, 252);
    }

    var hasRoute = track && track.has_route && drawRoute({ x: PAD, y: 310, w: W - 2 * PAD, h: 660 });
    if (track && track.has_elevation) {
      drawElevation(hasRoute ? { x: PAD, y: 1010, w: W - 2 * PAD, h: 150 } : { x: PAD, y: 420, w: W - 2 * PAD, h: 560 });
    }

    statList().forEach(function (stat, i) {
      var x = PAD + (i % 2) * ((W - 2 * PAD) / 2);
      var y = 1290 + Math.floor(i / 2) * 170;
      ctx.fillStyle = TEXT; ctx.font = font(76, 700);
      ctx.fillText(stat[0], x, y);
      ctx.fillStyle = TEXT_2; ctx.font = font(32);
      ctx.fillText(stat[1], x, y + 48);
    });

    if (data.summary) {
      ctx.fillStyle = TEXT; ctx.font = font(36);
      wrap(data.summary, W - 2 * PAD, 5).forEach(function (line, i) {
        ctx.fillText(line, PAD, 1610 + i * 50);
      });
    }

    ctx.fillStyle = TEXT_2; ctx.font = font(28);
    ctx.fillText(location.host, PAD, H - 50);
  }

  function toBlob() {
    return new Promise(function (resolve) { canvas.toBlob(resolve, "image/png"); });
  }

  openBtn.addEventListener("click", function () {
    draw();
    preview.classList.add("open");
    openBtn.textContent = "Redraw";
    toBlob().then(function (blob) {
      var file = new File([blob], "ride.png", { type: "image/png" });
      nativeBtn.hidden = !(navigator.canShare && navigator.canShare({ files: [file] }));
    });
  });

  privacy.addEventListener("change", function () {
    if (preview.classList.contains("open")) draw();
  });

  downloadBtn.addEventListener("click", function () {
    toBlob().then(function (blob) {
      var a = document.createElement("a");
      a.href = URL.createObjectURL(blob);
      a.download = "ride-summary.png";
      document.body.appendChild(a);
      a.click();
      a.remove();
      setTimeout(function () { URL.revokeObjectURL(a.href); }, 1000);
    });
  });

  nativeBtn.addEventListener("click", function () {
    toBlob().then(function (blob) {
      var file = new File([blob], "ride.png", { type: "image/png" });
      navigator.share({ files: [file], title: "My ride" }).catch(function () { /* cancelled */ });
    });
  });
})();
