/* Keeps the scenes of a dashboard, and the time markers on its plots, at the
 * same time. Runs in the browser only, so playback does not wait for Python.
 * The messages are described in svt/rendering/viewer/README.md.
 */
(() => {
  "use strict";

  let time = null;
  let leader = null; // the scene that was last played or scrubbed

  function send(frame, event) {
    frame.contentWindow.postMessage({ source: "svt-dashboard", event, time }, "*");
  }

  /** Move the marker of a plot, which is drawn over it to leave the figure as is. */
  function placeMarker(plot) {
    const panel = plot.closest("[data-time-scale]");
    let marker = panel.querySelector(".svt-time-marker");
    if (!marker) {
      marker = document.createElement("div");
      marker.className = "svt-time-marker";
      panel.append(marker);
    }
    const layout = plot._fullLayout;
    const axis = layout && layout.xaxis;
    const x = axis && time !== null ? axis.d2p(time * Number(panel.dataset.timeScale)) : NaN;
    marker.hidden = !(x >= 0 && x <= axis._length);
    if (marker.hidden) return;
    marker.style.left = `${axis._offset + x - 1}px`;
    marker.style.top = `${layout._size.t}px`;
    marker.style.height = `${layout._size.h}px`;
  }

  const followed = new WeakSet();

  /** Plots appear some time after the page, and again if a callback replaces them. */
  function findPlots() {
    for (const plot of document.querySelectorAll("[data-time-scale] .js-plotly-plot")) {
      if (followed.has(plot) || !plot.on) continue;
      followed.add(plot);
      plot.on("plotly_afterplot", () => placeMarker(plot));
      plot.on("plotly_relayouting", () => placeMarker(plot));
      placeMarker(plot);
    }
  }
  new MutationObserver(findPlots).observe(document.documentElement, {
    childList: true,
    subtree: true,
  });

  window.addEventListener("message", (event) => {
    if (!event.data || event.data.source !== "svt-scene") return;
    const frames = [...document.querySelectorAll("iframe.svt-scene")];
    const sender = frames.find((frame) => frame.contentWindow === event.source);
    if (!sender) return;
    if (event.data.event === "ready" && time !== null) {
      send(sender, "time");
      return;
    }
    if (event.data.event === "control") {
      leader = sender;
      send(sender, "accepted");
    }
    // Another scene may have taken over since the sender played this frame
    if (event.data.event === "time" && sender !== leader) return;
    time = event.data.time;
    for (const frame of frames) if (frame !== sender) send(frame, "time");
    document.querySelectorAll("[data-time-scale] .js-plotly-plot").forEach(placeMarker);
  });
})();
