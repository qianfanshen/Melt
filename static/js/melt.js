/* MELT project page. */
(function () {
  'use strict';
  // Appended to every video URL: bump it whenever videos are replaced, so browsers do not show a cached copy.
  var MEDIA_VERSION = '20261212-all-swipe';
  var REDUCED = window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches;

  /* ------------------------------------------------------------------ content */
  var KINDS = { rgb: 'RGB', temp: 'Temperature', phase: 'Phase' };
  // Legends. The phase colours must match the phase renders.
  var SOLID_LIQUID = '<i class="dot" style="background:#2828a8"></i><span>Solid</span>' +
                     '<i class="dot" style="background:#a81818"></i><span>Liquid</span>';
  var LEGENDS = {
    temp: '<span>Low</span><i class="ramp"></i><span>High</span>',
    phase: SOLID_LIQUID + '<i class="dot" style="background:#2e9e4f"></i><span>Gas</span>'
  };

  var SCENES = [
    { label: 'Ice castle', title: 'An ice castle melts into its tray', dir: 'videos/showcase/ice-castle',
      ratio: '16 / 9', twoPhases: true, swipe: true,
      text: 'The ice castle and its arches gradually soften and melt into water. Meltwater runs down the towers and pools in the tray as the remaining ice collapses and disappears.' },
    { label: 'Garden', title: 'Snow in a garden, from noon to night', dir: 'videos/showcase/garden', swipe: true,
      text: 'Snow covers a reconstructed garden scene. As the sun moves across the sky the lit side melts first. ' +
            'On the table most of the meltwater evaporates and a few drops fall from its edge, on the ground it ' +
            'forms puddles, and what is left in the shade refreezes after sunset.' },
    { label: 'Rime frost', title: 'Frost grows on windblown leaves', dir: 'videos/showcase/rime',
      ratio: '16 / 9', twoPhases: true, swipe: true,
      text: 'Supercooled fog blows across nettle leaves. Droplets freeze where they land. ' +
            'As the leaves sway, the ice along their windward edges catches more droplets and grows.' },
    { label: 'Chocolate shell', title: 'Warm chocolate spills over a shell', dir: 'videos/showcase/chocolate-shell',
      ratio: '16 / 9', twoPhases: true, swipe: true,
      text: 'A stream of warm chocolate pours onto a filled chocolate shell. The rim softens and the filling spills over, ' +
            'collecting on the cooler plate.' },
    { label: 'Butter', title: 'Butter melts in a hot pan', dir: 'videos/showcase/butter', ratio: '16 / 9', swipe: true,
      text: 'A blue gas flame heats the pan from below. The butter melts first where it touches the metal. ' +
            'As the pan turns gently, liquid butter spreads across the base and steam rises above it.' },
    { label: 'Coffee', title: 'Hot coffee over ice', dir: 'videos/showcase/coffee', swipe: true,
      text: 'Ice cubes drop into an empty glass and hot coffee is poured over them. The ice melts where the coffee ' +
            'touches it, vapour rises from the surface, and the cubes that survive float in the cooled drink.' },
    { label: 'Chocolate bar', title: 'Chocolate under a heat lamp', dir: 'videos/showcase/chocolate', swipe: true,
      text: 'A heat lamp softens a chocolate bar on a tilted plate. The melted layer creeps downhill, and once the ' +
            'lamp is switched off it sets again on the cold plate.' },
    { label: 'Candle', title: 'A candle in a draft, then blown out', dir: 'videos/showcase/candle', swipe: true,
      text: 'Molten wax flows down the pillar and spreads from its base onto the saucer. After the flame goes out, ' +
            'smoke rises from the wick while the wax on the pillar cools and sets.' }
  ];
  var SHOWCASES = {
    sources: {
      title: 'Different heat sources',
      variants: [
        { label: 'Hot ground', dir: 'videos/spot/normal_bottom',
          text: 'The hot ground heats the object from below, so it melts and collapses from the base.' },
        { label: 'Lamp', dir: 'videos/spot/radiation_1',
          text: 'Radiation from a street light heats the object from the front.' },
        { label: 'Convection', dir: 'videos/spot/convection',
          text: 'Warm air heats the object from all sides by convection. The thin parts (horns, ears and hooves) melt ' +
                'first, then the whole body softens and slumps into a puddle.' }
      ]
    },
    materials: {
      title: 'Different materials',
      variants: [
        { label: 'Ice', dir: 'videos/bunny/ice',
          text: 'Ice turns from solid to liquid as heat is applied and the meltwater spreads thinly.' },
        { label: 'Ice cream', dir: 'videos/bunny/ice_cream',
          text: 'Ice cream has different thermal properties from ice and melts into a softer, more viscous flow.' },
        { label: 'Chocolate', dir: 'videos/bunny/chocolate',
          text: 'Hot chocolate is placed on a cold surface and gradually solidifies.' }
      ]
    }
  };

  // Comparison with video generation models.
  var METHODS = [
    ['real', 'Real Reference'], ['ours', 'MELT (ours)'], ['Gen-4', 'Gen-4'], ['kling', 'Kling'],
    ['cogvideox', 'CogVideoX'], ['ltx_video', 'LTX-Video'], ['wan2.1', 'Wan2.1']
  ];
  // models: the video models run on that scene (default: all of METHODS); real/ours are the captured video and the
  // MELT simulation rendered over the capture's clean plate.
  var COMPARE = [
    { key: 'kitty', label: 'Kitty',
      prompt: 'A close-up video of a kitty-shaped ice cream slowly melting on the table in natural daylight. The melting process is realistic and physically accurate, with the ice cream softening, collapsing, and forming creamy puddles that reflect light naturally. The camera is static, cinematic realism.' },
    { key: 'ice_cube_071', label: 'Ice cube',
      prompt: 'A close-up video of a translucent ice cube infused with blue ink slowly melting on the table in natural daylight. The melting is physically accurate — water droplets form and slide off, and the blue ink gradually diffuses into the meltwater. The camera is static, cinematic realism.' },
    { key: 'ice_cream_074', label: 'Ice cream block',
      prompt: 'A close-up video of a scoop of vanilla ice cream slowly melting on the table in natural daylight. The melting process is realistic and physically accurate, with the ice cream softening, collapsing, and forming creamy puddles that reflect light naturally. The camera is static, with cinematic lighting' }
  ];

  /* ------------------------------------------------------------------ helpers */
  function el(tag, cls, text) {
    var e = document.createElement(tag);
    if (cls) e.className = cls;
    if (text != null) e.textContent = text;
    return e;
  }

  var ICON_PAUSE = '<svg viewBox="0 0 16 16" aria-hidden="true"><rect x="3" y="2.5" width="3.5" height="11" rx="1"/><rect x="9.5" y="2.5" width="3.5" height="11" rx="1"/></svg>';
  var ICON_PLAY = '<svg viewBox="0 0 16 16" aria-hidden="true"><polygon points="3.5,2.5 13.5,8 3.5,13.5"/></svg>';
  var MP4_PROBE = document.createElement('video');
  var MP4_SUPPORTED = !!MP4_PROBE.canPlayType('video/mp4; codecs="avc1.640028"');
  var WEBM_SUPPORTED = !!MP4_PROBE.canPlayType('video/webm; codecs="vp9"');

  /* ------------------------------------------------------------------ lightbox */
  var lightbox = document.getElementById('lightbox');
  var lbVideo = document.getElementById('lightbox-video');
  var lbTitle = document.getElementById('lightbox-title');
  var lbDirect = document.getElementById('lightbox-direct');
  var lastFocused = null;

  function openLightbox(title, url) {
    if (!lightbox || !lbVideo) { window.open(url, '_blank', 'noopener'); return; }
    lastFocused = document.activeElement;
    lbTitle.textContent = title;
    lbDirect.href = url;
    lbVideo.src = url;
    lightbox.hidden = false;
    document.body.style.overflow = 'hidden';
    lbVideo.play().catch(function () {});
    var closeBtn = lightbox.querySelector('.lightbox-close');
    if (closeBtn) closeBtn.focus();
  }
  function closeLightbox() {
    if (!lightbox || lightbox.hidden) return;
    lbVideo.pause();
    lbVideo.removeAttribute('src');
    lbVideo.load();
    lightbox.hidden = true;
    document.body.style.overflow = '';
    if (lastFocused && lastFocused.focus) lastFocused.focus();
  }
  if (lightbox) {
    lightbox.addEventListener('click', function (e) {
      if (e.target && e.target.getAttribute('data-close') === '1') closeLightbox();
    });
    document.addEventListener('keydown', function (e) {
      if (e.key === 'Escape' && !lightbox.hidden) closeLightbox();
    });
  }

  /* ------------------------------------------------------------------ visibility observer */
  var players = new Map();
  var observer = 'IntersectionObserver' in window ? new IntersectionObserver(function (entries) {
    entries.forEach(function (entry) {
      var fn = players.get(entry.target);
      if (fn) fn(entry.isIntersecting);
    });
  }, { rootMargin: '150px 0px' }) : null;
  document.addEventListener('visibilitychange', function () {
    players.forEach(function (update) { update(); });
  });

  /* ------------------------------------------------------------------ single-view video slot */
  function makeSlot(caption, opts) {
    opts = opts || {};
    var root = el('figure', 'vslot' + (opts.cls ? ' ' + opts.cls : ''));
    var frame = el('div', 'vframe' + (opts.wide ? ' wide' : ''));
    var video = el('video');
    video.muted = true; video.loop = true; video.playsInline = true; video.preload = 'metadata';
    video.setAttribute('muted', ''); video.setAttribute('playsinline', '');
    video.setAttribute('aria-label', caption);
    video.controls = REDUCED;
    frame.appendChild(video);

    var prog = el('div', 'vprog'), progFill = el('div', 'vprog-fill');
    prog.appendChild(progFill);
    frame.appendChild(prog);

    var pauseBtn = el('button', 'vpause-btn');
    pauseBtn.type = 'button';
    frame.appendChild(pauseBtn);

    var error = el('div', 'video-error'), retry = el('button', null, 'Retry');
    var direct = el('a', null, 'Open MP4');
    retry.type = 'button'; direct.target = '_blank'; direct.rel = 'noopener';
    error.appendChild(el('span', null, 'Video could not load.'));
    error.appendChild(retry); error.appendChild(direct); error.hidden = true;
    frame.appendChild(error);
    root.appendChild(frame);
    if (!opts.noCaption) root.appendChild(el('figcaption', null, caption));

    var src, resumeAt = 0, inView = !observer, releaseTimer, rafId = 0;
    var useWebM = !MP4_SUPPORTED, userPaused = REDUCED, toggleHandler = null;

    function time() { return video.readyState >= 1 ? video.currentTime : resumeAt; }
    function syncProgress() {
      var d = video.duration;
      var pct = (d && isFinite(d) && d > 0) ? Math.min(100, Math.max(0, (video.currentTime / d) * 100)) : 0;
      progFill.style.width = pct.toFixed(2) + '%';
    }
    function stopProgressLoop() {
      if (rafId) { cancelAnimationFrame(rafId); rafId = 0; }
    }
    function startProgressLoop() {
      stopProgressLoop();
      if (video.paused || !inView || document.hidden) return;
      function tick() {
        syncProgress();
        if (!video.paused && inView && !document.hidden) rafId = requestAnimationFrame(tick);
        else rafId = 0;
      }
      rafId = requestAnimationFrame(tick);
    }
    function renderPauseUi() {
      frame.classList.toggle('paused', userPaused);
      if (userPaused) {
        pauseBtn.innerHTML = ICON_PLAY + '<span>Paused</span>';
        pauseBtn.setAttribute('aria-label', 'Play ' + caption);
      } else {
        pauseBtn.innerHTML = ICON_PAUSE + '<span>Pause</span>';
        pauseBtn.setAttribute('aria-label', 'Pause ' + caption);
      }
    }
    renderPauseUi();

    function load() {
      var path = useWebM ? src.replace(/\.mp4$/, '.webm') : src;
      video.src = path + '?v=' + MEDIA_VERSION;
    }
    function update(intersects) {
      if (typeof intersects === 'boolean') inView = intersects;
      clearTimeout(releaseTimer);
      if (!src) return;
      if (inView && !document.hidden) {
        if (!error.hidden) return;
        if (!video.hasAttribute('src')) load();
        if (!userPaused) {
          video.play().catch(function (err) {
            if (err.name === 'NotAllowedError') video.controls = true;
          });
        } else {
          video.pause();
          stopProgressLoop();
        }
      } else {
        video.pause();
        stopProgressLoop();
        if (video.hasAttribute('src')) releaseTimer = setTimeout(function () {
          resumeAt = time();
          video.removeAttribute('src');
          video.load();
        }, 3000);
      }
    }

    function setPaused(nextPaused) {
      userPaused = !!nextPaused;
      renderPauseUi();
      if (!src || !inView || document.hidden || !error.hidden) return;
      if (userPaused) {
        video.pause();
        stopProgressLoop();
        syncProgress();
      } else {
        if (!video.hasAttribute('src')) load();
        video.play().catch(function (err) {
          if (err.name === 'NotAllowedError') video.controls = true;
        });
      }
    }

    frame.addEventListener('click', function (e) {
      if (video.controls) return;
      if (e.target && e.target.closest && e.target.closest('.video-error')) return;
      var next = !userPaused;
      if (toggleHandler) toggleHandler(next);
      else setPaused(next);
    });
    pauseBtn.addEventListener('click', function (e) {
      e.stopPropagation();
      var next = !userPaused;
      if (toggleHandler) toggleHandler(next);
      else setPaused(next);
    });

    video.addEventListener('play', startProgressLoop);
    video.addEventListener('pause', function () { stopProgressLoop(); syncProgress(); });
    video.addEventListener('ended', function () { stopProgressLoop(); syncProgress(); });
    video.addEventListener('timeupdate', syncProgress);
    video.addEventListener('seeked', syncProgress);
    video.addEventListener('loadedmetadata', function () {
      if (resumeAt > 0 && Number.isFinite(video.duration)) video.currentTime = resumeAt < video.duration ? resumeAt : 0;
      if (!opts.fixedAspect && video.videoWidth) frame.style.aspectRatio = video.videoWidth + ' / ' + video.videoHeight;
      syncProgress();
    });
    video.addEventListener('error', function () {
      if (!video.hasAttribute('src') || !video.error) return;
      if (!useWebM && WEBM_SUPPORTED) {
        resumeAt = time(); useWebM = true;
        video.removeAttribute('src'); update();
      } else {
        error.hidden = false;
      }
    });
    retry.addEventListener('click', function (e) {
      e.stopPropagation();
      error.hidden = true; useWebM = !MP4_SUPPORTED;
      load();
      if (!userPaused) video.play().catch(function () { video.controls = true; });
    });
    players.set(frame, update);
    if (observer) observer.observe(frame);
    return {
      root: root, frame: frame, video: video,
      setPaused: setPaused,
      onToggle: function (fn) { toggleHandler = fn; },
      set: function (path, keepTime) {
        var nextTime = keepTime ? time() : 0;
        clearTimeout(releaseTimer);
        stopProgressLoop();
        if (video.hasAttribute('src')) {
          video.removeAttribute('src');
          video.load();
        }
        src = path; resumeAt = nextTime; useWebM = !MP4_SUPPORTED;
        error.hidden = true; video.controls = REDUCED;
        if (!keepTime) progFill.style.width = '0%';
        direct.href = path + '?v=' + MEDIA_VERSION;
        video.poster = path.replace(/\.mp4$/, '.poster.jpg') + '?v=' + MEDIA_VERSION;
        update();
      }
    };
  }

  /* ------------------------------------------------------------------ multi-view stacked video slot */
  // Keeps RGB / Temperature / Phase as stacked <video> layers so switching views seeks
  // offscreen and crossfades without flashing black or jumping back to the t=0 poster.
  function makeMultiViewSlot(paths, labels, opts) {
    opts = opts || {};
    var root = el('figure', 'vslot' + (opts.cls ? ' ' + opts.cls : ''));
    var frame = el('div', 'vframe' + (opts.wide ? ' wide' : ''));
    var layers = paths.map(function (path, i) {
      var v = el('video', 'vlayer' + (i === 0 ? ' active' : ''));
      v.muted = true; v.loop = true; v.playsInline = true; v.preload = i === 0 ? 'auto' : 'none';
      v.setAttribute('muted', ''); v.setAttribute('playsinline', '');
      v.setAttribute('aria-label', labels[i]);
      v.controls = REDUCED && !opts.gallery;
      if (!opts.gallery) v.poster = path.replace(/\.mp4$/, '.poster.jpg') + '?v=' + MEDIA_VERSION;
      else if (i === 0) v.poster = opts.preview;
      frame.appendChild(v);
      return { video: v, path: path, useWebM: !MP4_SUPPORTED, failed: false };
    });

    var ICON_SWIPE = '<svg viewBox="0 0 24 24" aria-hidden="true"><polyline points="9 18 3 12 9 6"/><polyline points="15 6 21 12 15 18"/></svg>';
    var swipeNames = opts.swipeLabels || ['RGB', 'Temperature', 'Phase'];
    var swipeDivider = null, swipeLeftTag = null, swipeRightTag = null;
    if (opts.swipe) {
      swipeDivider = el('div', 'swipe-divider');
      var swipeHandle = el('div', 'swipe-handle');
      swipeHandle.innerHTML = ICON_SWIPE;
      swipeDivider.appendChild(swipeHandle);
      swipeLeftTag = el('span', 'swipe-tag left', swipeNames[0]);
      swipeRightTag = el('span', 'swipe-tag right', swipeNames[1]);
      frame.appendChild(swipeDivider);
      frame.appendChild(swipeLeftTag);
      frame.appendChild(swipeRightTag);
    }

    var prog = el('div', 'vprog'), progFill = el('div', 'vprog-fill');
    prog.appendChild(progFill);
    frame.appendChild(prog);

    var pauseBtn = el('button', 'vpause-btn');
    pauseBtn.type = 'button';
    frame.appendChild(pauseBtn);

    var error = el('div', 'video-error'), retry = el('button', null, 'Retry');
    var direct = el('a', null, 'Open MP4');
    retry.type = 'button'; direct.target = '_blank'; direct.rel = 'noopener';
    error.appendChild(el('span', null, 'Video could not load.'));
    error.appendChild(retry); error.appendChild(direct); error.hidden = true;
    frame.appendChild(error);
    root.appendChild(frame);

    var activeIdx = 0, desiredIdx = 0, switchToken = 0;
    var enabled = opts.enabled !== false, intersectsViewport = !observer;
    var resumeAt = 0, inView = intersectsViewport && enabled, releaseTimer, rafId = 0;
    var userPaused = REDUCED, toggleHandler = null, siblingsQueued = false;
    var swipeMode = !!(opts.swipe && opts.swipeDefault);
    var swipePos = 0.08, swipeLastTs = 0, dragSeg = 0, dragging = false;
    var SWIPE_SEG_SEC = 3.5;

    function activeVideo() { return layers[swipeMode ? 0 : activeIdx].video; }
    function currentTime() {
      var v = activeVideo();
      return v.readyState >= 1 ? v.currentTime : resumeAt;
    }
    function showSwipeSingle(idx) {
      for (var k = 0; k < layers.length; k++) {
        var v = layers[k].video;
        v.style.opacity = k === idx ? '1' : '0';
        v.style.zIndex = k === idx ? '2' : '1';
        v.style.clipPath = 'none';
      }
      if (swipeLeftTag) { swipeLeftTag.textContent = swipeNames[idx]; swipeLeftTag.classList.add('show'); }
      if (swipeRightTag) swipeRightTag.classList.remove('show');
      if (swipeDivider) swipeDivider.classList.remove('show');
    }
    function showSwipeSplit(leftIdx, rightIdx, splitPct) {
      var sp = Math.min(100, Math.max(0, splitPct));
      for (var k = 0; k < layers.length; k++) {
        var v = layers[k].video;
        if (k === leftIdx) {
          v.style.opacity = '1'; v.style.zIndex = '2'; v.style.clipPath = 'none';
        } else if (k === rightIdx) {
          v.style.opacity = '1'; v.style.zIndex = '3'; v.style.clipPath = 'inset(0 0 0 ' + sp.toFixed(2) + '%)';
        } else {
          v.style.opacity = '0'; v.style.zIndex = '1'; v.style.clipPath = 'none';
        }
      }
      if (swipeDivider) {
        swipeDivider.style.left = sp.toFixed(2) + '%';
        swipeDivider.classList.toggle('show', sp > 0.5 && sp < 99.5);
      }
      if (swipeLeftTag) {
        swipeLeftTag.textContent = swipeNames[leftIdx];
        swipeLeftTag.classList.toggle('show', sp >= 14);
      }
      if (swipeRightTag) {
        swipeRightTag.textContent = swipeNames[rightIdx];
        swipeRightTag.classList.toggle('show', sp <= 86);
      }
    }
    function renderSwipe(now) {
      if (!swipeMode || !opts.swipe) return;
      var ts = typeof now === 'number' ? now : performance.now();
      if (!dragging && !userPaused && !REDUCED) {
        if (swipeLastTs > 0) {
          var dt = Math.min(0.1, Math.max(0, (ts - swipeLastTs) / 1000));
          swipePos = (swipePos + dt / SWIPE_SEG_SEC) % layers.length;
        }
        swipeLastTs = ts;
      } else {
        swipeLastTs = ts;
      }
      var seg = Math.floor(swipePos) % layers.length;
      var nextSeg = (seg + 1) % layers.length;
      var u = swipePos - Math.floor(swipePos);
      showSwipeSplit(seg, nextSeg, (1 - u) * 100);
    }
    function syncSwipeLayers() {
      if (!swipeMode) return;
      var lead = layers[0].video;
      if (!lead || lead.paused || lead.readyState < 1) return;
      for (var k = 1; k < layers.length; k++) {
        var v = layers[k].video;
        if (v.readyState >= 1 && Math.abs(v.currentTime - lead.currentTime) > 0.08) {
          try { v.currentTime = lead.currentTime; } catch (_) {}
        }
        if (v.paused && !userPaused && inView && !document.hidden && !layers[k].failed) {
          v.play().catch(function () {});
        }
      }
    }
    function clearSwipeStyles() {
      for (var k = 0; k < layers.length; k++) {
        var v = layers[k].video;
        v.style.opacity = '';
        v.style.zIndex = '';
        v.style.clipPath = '';
      }
      if (swipeLeftTag) swipeLeftTag.classList.remove('show');
      if (swipeRightTag) swipeRightTag.classList.remove('show');
      if (swipeDivider) swipeDivider.classList.remove('show');
    }
    function syncProgress() {
      var v = activeVideo(), d = v.duration;
      var pct = (d && isFinite(d) && d > 0) ? Math.min(100, Math.max(0, (v.currentTime / d) * 100)) : 0;
      progFill.style.width = pct.toFixed(2) + '%';
    }
    function stopProgressLoop() {
      if (rafId) { cancelAnimationFrame(rafId); rafId = 0; }
    }
    function startProgressLoop() {
      stopProgressLoop();
      var v = activeVideo();
      if (v.paused || !inView || document.hidden) return;
      swipeLastTs = performance.now();
      function tick(now) {
        syncProgress();
        if (swipeMode) {
          syncSwipeLayers();
          renderSwipe(now);
        }
        var cur = activeVideo();
        if (!cur.paused && inView && !document.hidden) rafId = requestAnimationFrame(tick);
        else rafId = 0;
      }
      rafId = requestAnimationFrame(tick);
    }
    function renderPauseUi() {
      frame.classList.toggle('paused', userPaused);
      var lbl = labels[desiredIdx] || 'video';
      if (userPaused) {
        pauseBtn.innerHTML = ICON_PLAY + '<span>Paused</span>';
        pauseBtn.setAttribute('aria-label', 'Play ' + lbl);
      } else {
        pauseBtn.innerHTML = ICON_PAUSE + '<span>Pause</span>';
        pauseBtn.setAttribute('aria-label', 'Pause ' + lbl);
      }
    }
    renderPauseUi();

    function ensureLoaded(idx, preloadMode) {
      var item = layers[idx];
      var mode = preloadMode || 'auto';
      if (item.video.hasAttribute('src')) {
        if (mode === 'auto' && item.video.preload !== 'auto') item.video.preload = 'auto';
        return;
      }
      item.failed = false;
      item.video.preload = mode;
      if (opts.gallery && idx > 0 && !item.video.poster) {
        item.video.poster = item.path.replace(/\.mp4$/, '.poster.jpg') + '?v=' + MEDIA_VERSION;
      }
      var p = item.useWebM ? item.path.replace(/\.mp4$/, '.webm') : item.path;
      item.video.src = p + '?v=' + MEDIA_VERSION;
    }
    function preloadSiblings() {
      if (siblingsQueued || !inView || document.hidden) return;
      siblingsQueued = true;
      for (var i = 0; i < layers.length; i++) {
        if (i !== activeIdx) ensureLoaded(i, 'auto');
      }
    }

    layers.forEach(function (item, idx) {
      var v = item.video;
      v.addEventListener('canplay', function () {
        if (idx === activeIdx) preloadSiblings();
      });
      v.addEventListener('loadedmetadata', function () {
        if (!opts.fixedAspect && v.videoWidth && idx === activeIdx) {
          frame.style.aspectRatio = v.videoWidth + ' / ' + v.videoHeight;
        }
        if (idx === activeIdx && resumeAt > 0 && Number.isFinite(v.duration)) {
          v.currentTime = resumeAt < v.duration ? resumeAt : 0;
          syncProgress();
        }
      });
      v.addEventListener('play', function () { if (idx === activeIdx) startProgressLoop(); });
      v.addEventListener('pause', function () { if (idx === activeIdx) { stopProgressLoop(); syncProgress(); } });
      v.addEventListener('timeupdate', function () { if (idx === activeIdx) syncProgress(); });
      v.addEventListener('seeked', function () { if (idx === activeIdx) syncProgress(); });
      v.addEventListener('error', function () {
        if (!v.hasAttribute('src') || !v.error) return;
        if (!item.useWebM && WEBM_SUPPORTED) {
          item.useWebM = true;
          v.removeAttribute('src');
          ensureLoaded(idx);
          if (idx === desiredIdx && !userPaused && inView && !document.hidden) v.play().catch(function () {});
        } else {
          item.failed = true;
          if (idx === desiredIdx) {
            if (idx !== activeIdx) commitSwitch(idx);
            else {
              direct.href = item.path + '?v=' + MEDIA_VERSION;
              error.hidden = false;
            }
          }
        }
      });
    });

    var onPendingChange = null;
    function setPending(isPending) {
      if (onPendingChange) onPendingChange(isPending);
    }

    function commitSwitch(idx) {
      var prevIdx = activeIdx;
      activeIdx = idx;
      setPending(false);
      layers.forEach(function (item, i) {
        var on = i === idx;
        item.video.classList.toggle('active', on);
        if (!on) item.video.pause();
      });
      var cur = layers[idx].video;
      direct.href = layers[idx].path + '?v=' + MEDIA_VERSION;
      error.hidden = !layers[idx].failed;
      renderPauseUi();
      syncProgress();
      if (inView && !document.hidden && !userPaused && !layers[idx].failed) {
        cur.play().catch(function (err) {
          if (err.name === 'NotAllowedError') cur.controls = true;
        });
      } else {
        cur.pause();
        stopProgressLoop();
      }
      if (prevIdx !== idx) preloadSiblings();
    }

    function selectView(idx) {
      if (idx === desiredIdx && idx === activeIdx) return;
      desiredIdx = idx;
      renderPauseUi();
      var token = ++switchToken;
      var target = layers[idx].video;
      ensureLoaded(idx, 'auto');

      if (!inView || document.hidden) {
        commitSwitch(idx);
        return;
      }

      var revealed = false, pendingTimer = setTimeout(function () {
        if (!revealed && token === switchToken) setPending(true);
      }, 140);

      function reveal() {
        if (revealed || token !== switchToken) return;
        revealed = true;
        clearTimeout(pendingTimer);
        commitSwitch(idx);
      }
      function alignAndReveal() {
        if (token !== switchToken) return;
        var t = currentTime();
        var goal = Number.isFinite(target.duration) && t >= target.duration ? 0 : t;
        var needsSeek = Math.abs(target.currentTime - goal) > 0.04;
        if (needsSeek || target.seeking) {
          target.addEventListener('seeked', reveal, { once: true });
          if (needsSeek) {
            try { target.currentTime = goal; } catch (_) { reveal(); }
          }
        } else if (target.readyState >= 2) {
          reveal();
        } else {
          target.addEventListener('loadeddata', reveal, { once: true });
        }
      }
      // Keep the current layer playing smoothly while the target buffers & seeks;
      // only cross-fade once the target has decoded the aligned frame.
      if (target.readyState >= 1) alignAndReveal();
      else target.addEventListener('loadedmetadata', alignAndReveal, { once: true });
    }

    function setSwipeMode(on) {
      if (!opts.swipe) return;
      swipeMode = !!on;
      swipeLastTs = performance.now();
      frame.classList.toggle('swipe-mode', swipeMode);
      if (swipeMode) {
        activeIdx = 0;
        desiredIdx = 0;
        for (var k = 0; k < layers.length; k++) {
          layers[k].video.classList.toggle('active', k === 0);
        }
        if (inView && !document.hidden) {
          for (var j = 0; j < layers.length; j++) ensureLoaded(j, 'auto');
          var t = currentTime();
          for (var m = 1; m < layers.length; m++) {
            if (layers[m].video.readyState >= 1) {
              try { layers[m].video.currentTime = t; } catch (_) {}
            }
          }
          if (!userPaused) {
            layers.forEach(function (item) {
              if (!item.failed) item.video.play().catch(function () {});
            });
            startProgressLoop();
          }
        }
        renderSwipe();
      } else {
        clearSwipeStyles();
        layers.forEach(function (item, idx) {
          if (idx !== activeIdx) item.video.pause();
        });
      }
      renderPauseUi();
    }

    function update(intersects) {
      if (typeof intersects === 'boolean') intersectsViewport = intersects;
      inView = enabled && intersectsViewport;
      clearTimeout(releaseTimer);
      if (inView && !document.hidden) {
        frame.classList.toggle('swipe-mode', swipeMode);
        if (swipeMode) {
          for (var k = 0; k < layers.length; k++) ensureLoaded(k, 'auto');
          if (!userPaused) {
            layers.forEach(function (item) {
              if (!item.failed) item.video.play().catch(function () {});
            });
            startProgressLoop();
          } else {
            layers.forEach(function (item) { item.video.pause(); });
            stopProgressLoop();
          }
          renderSwipe();
        } else {
          ensureLoaded(activeIdx);
          if (desiredIdx !== activeIdx) selectView(desiredIdx);
          var cur = activeVideo();
          if (!userPaused && desiredIdx === activeIdx && !layers[activeIdx].failed) {
            cur.play().catch(function (err) {
              if (err.name === 'NotAllowedError') cur.controls = true;
            });
          } else {
            cur.pause();
            stopProgressLoop();
          }
          if (cur.readyState >= 2) preloadSiblings();
        }
      } else {
        layers.forEach(function (item) { item.video.pause(); });
        stopProgressLoop();
        releaseTimer = setTimeout(function () {
          resumeAt = currentTime();
          siblingsQueued = false;
          layers.forEach(function (item) {
            if (item.video.hasAttribute('src')) {
              item.video.removeAttribute('src');
              item.video.load();
            }
          });
        }, opts.gallery ? 12000 : 6000);
      }
    }

    function setPaused(nextPaused) {
      userPaused = !!nextPaused;
      renderPauseUi();
      if (!inView || document.hidden || layers[activeIdx].failed) return;
      if (swipeMode) {
        if (userPaused) {
          layers.forEach(function (item) { item.video.pause(); });
          stopProgressLoop();
          syncProgress();
        } else {
          for (var k = 0; k < layers.length; k++) ensureLoaded(k, 'auto');
          layers.forEach(function (item) {
            if (!item.failed) item.video.play().catch(function () {});
          });
          startProgressLoop();
        }
        return;
      }
      var cur = activeVideo();
      if (userPaused) {
        cur.pause();
        stopProgressLoop();
        syncProgress();
      } else {
        ensureLoaded(activeIdx);
        cur.play().catch(function (err) {
          if (err.name === 'NotAllowedError') cur.controls = true;
        });
      }
    }

    if (opts.swipe) {
      function setSplitFromClientX(clientX) {
        var rect = frame.getBoundingClientRect();
        if (!rect.width) return;
        var sp = Math.min(99.9, Math.max(0.1, ((clientX - rect.left) / rect.width) * 100));
        swipePos = dragSeg + (1 - sp / 100);
        renderSwipe(performance.now());
      }
      frame.addEventListener('pointerdown', function (e) {
        if (!swipeMode) return;
        if (e.target && e.target.closest && (e.target.closest('.vpause-btn') || e.target.closest('.video-error'))) return;
        dragging = true;
        dragSeg = Math.floor(swipePos) % layers.length;
        frame.classList.add('dragging');
        if (frame.setPointerCapture) {
          try { frame.setPointerCapture(e.pointerId); } catch (_) {}
        }
        setSplitFromClientX(e.clientX);
      });
      frame.addEventListener('pointermove', function (e) {
        if (!dragging) return;
        setSplitFromClientX(e.clientX);
      });
      function endDrag(e) {
        if (!dragging) return;
        dragging = false;
        swipeLastTs = performance.now();
        frame.classList.remove('dragging');
        if (frame.releasePointerCapture && e && e.pointerId != null) {
          try { frame.releasePointerCapture(e.pointerId); } catch (_) {}
        }
      }
      frame.addEventListener('pointerup', endDrag);
      frame.addEventListener('pointercancel', endDrag);
    }

    frame.addEventListener('click', function (e) {
      if (swipeMode) return;
      if (activeVideo().controls) return;
      if (e.target && e.target.closest && e.target.closest('.video-error')) return;
      var next = !userPaused;
      if (toggleHandler) toggleHandler(next);
      else setPaused(next);
    });
    pauseBtn.addEventListener('click', function (e) {
      e.stopPropagation();
      var next = !userPaused;
      if (toggleHandler) toggleHandler(next);
      else setPaused(next);
    });
    retry.addEventListener('click', function (e) {
      e.stopPropagation();
      var item = layers[desiredIdx];
      item.failed = false; item.useWebM = !MP4_SUPPORTED;
      error.hidden = true;
      item.video.removeAttribute('src');
      if (desiredIdx !== activeIdx) { selectView(desiredIdx); return; }
      ensureLoaded(activeIdx);
      if (!userPaused) item.video.play().catch(function () { item.video.controls = true; });
    });

    direct.href = layers[0].path + '?v=' + MEDIA_VERSION;
    players.set(frame, update);
    if (observer) observer.observe(frame);
    else update(true);

    return {
      root: root, frame: frame,
      getVideo: activeVideo,
      getDesiredIdx: function () { return desiredIdx; },
      setEnabled: function (on) { enabled = on; update(); },
      selectView: selectView,
      setSwipeMode: setSwipeMode,
      resetTime: function () {
        resumeAt = 0;
        swipePos = 0.08;
        swipeLastTs = 0;
        layers.forEach(function (item) {
          if (item.video.readyState >= 1) {
            try { item.video.currentTime = 0; } catch (_) {}
          }
        });
      },
      isPaused: function () { return userPaused; },
      isManualSwipe: function () { return dragging; },
      preload: function (idx, mode) { ensureLoaded(idx == null ? desiredIdx : idx, mode); },
      onPending: function (fn) { onPendingChange = fn; },
      setPaused: setPaused,
      onToggle: function (fn) { toggleHandler = fn; }
    };
  }

  function linkPauseGroup(slots) {
    slots.forEach(function (slot) {
      slot.onToggle(function (nextPaused) {
        slots.forEach(function (s) { s.setPaused(nextPaused); });
      });
    });
  }

  // Keep the videos of one row on the same frame and pause/resume together.
  function syncGroup(slots) {
    linkPauseGroup(slots);
    var lead = slots[0].video;
    lead.addEventListener('timeupdate', function () {
      for (var i = 1; i < slots.length; i++) {
        var v = slots[i].video;
        if (v.readyState < 2 || !isFinite(v.duration) || Math.abs(v.duration - lead.duration) > 0.3) continue;
        if (Math.abs(v.currentTime - lead.currentTime) > 0.2) v.currentTime = lead.currentTime;
      }
    });
  }

  function syncMultiGroup(slots) {
    linkPauseGroup(slots);
    setInterval(function () {
      var lead = slots[0].getVideo();
      if (!lead || lead.paused || lead.readyState < 2 || !isFinite(lead.duration)) return;
      for (var i = 1; i < slots.length; i++) {
        var v = slots[i].getVideo();
        if (!v || v.paused || v.readyState < 2 || !isFinite(v.duration) || Math.abs(v.duration - lead.duration) > 0.3) continue;
        if (Math.abs(v.currentTime - lead.currentTime) > 0.2) v.currentTime = lead.currentTime;
      }
    }, 450);
  }

  function makeTabs(container, labels, onPick, onHover) {
    var btns = labels.map(function (label, i) {
      var b = el('button', i === 0 ? 'on' : null, label);
      b.type = 'button';
      b.setAttribute('aria-pressed', i === 0 ? 'true' : 'false');
      b.addEventListener('click', function (ev) {
        btns.forEach(function (o, j) { o.classList.toggle('on', j === i); o.setAttribute('aria-pressed', j === i ? 'true' : 'false'); });
        onPick(i, ev);
      });
      if (onHover) {
        b.addEventListener('mouseenter', function () { onHover(i); });
        b.addEventListener('focus', function () { onHover(i); });
      }
      container.appendChild(b);
      return b;
    });
    return btns;
  }

  /* ------------------------------------------------------------------ simulated scenes */
  function buildScene(root, scene) {
    var text = el('div', 'sc-text'), media = el('div', 'sc-media');
    text.appendChild(el('h3', null, scene.title));
    text.appendChild(el('p', null, scene.text));
    if (scene.detail) {
      var detailBtn = el('button', 'detail-btn');
      detailBtn.type = 'button';
      detailBtn.innerHTML = ICON_PLAY + '<span>' + scene.detail + '</span>';
      var detailUrl = scene.dir + '/table-edge.mp4?v=' + MEDIA_VERSION;
      detailBtn.addEventListener('click', function () {
        openLightbox(scene.label + ' — ' + scene.detail, detailUrl);
      });
      text.appendChild(detailBtn);
    }

    var keys = ['rgb', 'temp', 'phase'];
    var paths = keys.map(function (k) { return scene.dir + '/' + k + '.mp4'; });
    var labels = keys.map(function (k) { return scene.label + ' — ' + KINDS[k]; });
    var hasSwipe = !!scene.swipe;
    var slot = makeMultiViewSlot(paths, labels, {
      fixedAspect: true,
      gallery: true,
      enabled: false,
      preview: scene.dir + '/gallery.jpg',
      swipe: hasSwipe,
      swipeDefault: hasSwipe,
      swipeLabels: keys.map(function (k) { return KINDS[k]; })
    });
    slot.frame.style.aspectRatio = scene.ratio || '1296 / 840';

    var bar = el('div', 'viewbar'), views = el('div', 'tabs views');
    var legend = el('div', 'legend-inline');
    views.setAttribute('role', 'group');
    views.setAttribute('aria-label', scene.label + ' view');
    bar.appendChild(views); bar.appendChild(legend);
    media.appendChild(slot.root); media.appendChild(bar);
    root.appendChild(text); root.appendChild(media);

    var tabLabels = hasSwipe ? ['Swipe'].concat(keys.map(function (k) { return KINDS[k]; })) : keys.map(function (k) { return KINDS[k]; });
    views.style.setProperty('--cols', tabLabels.length);

    var selected = 0;
    var viewBtns = makeTabs(
      views,
      tabLabels,
      function (j) {
        if (hasSwipe && j === 0) {
          selected = 0;
          views.style.setProperty('--selected', 0);
          legend.innerHTML = '';
          slot.setSwipeMode(true);
          return;
        }
        if (selected === j) return;
        selected = j;
        views.style.setProperty('--selected', j);
        var keyIdx = hasSwipe ? j - 1 : j;
        var key = keys[keyIdx];
        legend.innerHTML = key === 'phase' && scene.twoPhases ? SOLID_LIQUID : LEGENDS[key] || '';
        if (hasSwipe) slot.setSwipeMode(false);
        slot.selectView(keyIdx);
      },
      function (j) {
        if (hasSwipe && j === 0) {
          for (var k = 0; k < keys.length; k++) slot.preload(k, 'auto');
        } else {
          slot.preload(hasSwipe ? j - 1 : j, 'auto');
        }
      }
    );
    slot.onPending(function (pending) {
      viewBtns.forEach(function (b, k) { b.classList.toggle('loading', pending && k === selected); });
    });
    return slot;
  }

  (function buildGallery() {
    var gallery = document.getElementById('showcases'), track = document.getElementById('scene-list');
    var index = gallery.querySelector('.gallery-index'), count = gallery.querySelector('.gallery-count');
    var status = gallery.querySelector('.gallery-status');
    var prev = gallery.querySelector('.prev'), next = gallery.querySelector('.next');
    var autoBtn = gallery.querySelector('.gallery-auto');
    var active = -1, settleTimer, navLockUntil = 0;
    var autoEnabled = !REDUCED, galleryHovered = false, galleryVisible = true;
    var slideStartedAt = 0, lastVideoTime = 0, advanceQueued = false;

    function syncAutoBtn() {
      if (!autoBtn) return;
      autoBtn.classList.toggle('on', autoEnabled);
      autoBtn.setAttribute('aria-pressed', String(autoEnabled));
      autoBtn.textContent = autoEnabled ? 'Auto' : 'Manual';
    }
    syncAutoBtn();
    if (autoBtn) {
      autoBtn.addEventListener('click', function () {
        autoEnabled = !autoEnabled;
        syncAutoBtn();
      });
    }

    var slides = SCENES.map(function (scene, i) {
      var slide = el('article', 'gallery-slide');
      slide.setAttribute('role', 'group');
      slide.setAttribute('aria-roledescription', 'slide');
      slide.setAttribute('aria-label', (i + 1) + ' of ' + SCENES.length + ', ' + scene.label);
      slide.inert = true;
      track.appendChild(slide);
      var slot = buildScene(slide, scene);
      var button = el('button', 'gallery-thumb');
      button.type = 'button';
      button.setAttribute('aria-controls', 'scene-list');
      var img = el('img');
      img.src = scene.dir + '/gallery.jpg';
      img.alt = ''; img.decoding = 'async';
      button.append(img, el('span', null, scene.label));
      button.addEventListener('click', function () { go(i); });
      button.addEventListener('mouseenter', function () { slot.preload(slot.getDesiredIdx(), 'metadata'); });
      button.addEventListener('focus', function () { slot.preload(slot.getDesiredIdx(), 'metadata'); });
      index.appendChild(button);
      return { slide: slide, slot: slot, button: button, key: scene.dir.split('/').pop() };
    });

    function warmNeighbors(i) {
      var prevIdx = (i - 1 + slides.length) % slides.length;
      var nextIdx = (i + 1) % slides.length;
      slides[prevIdx].slot.preload(slides[prevIdx].slot.getDesiredIdx(), 'metadata');
      slides[nextIdx].slot.preload(slides[nextIdx].slot.getDesiredIdx(), 'metadata');
    }

    function activate(i, isAuto) {
      if (i === active) return;
      if (!isAuto && active >= 0 && /^https?:$/.test(location.protocol)) {
        var url = new URL(location.href);
        url.searchParams.set('scene', slides[i].key);
        history.replaceState(history.state, '', url);
      }
      active = i;
      slideStartedAt = Date.now();
      lastVideoTime = 0;
      advanceQueued = false;
      slides.forEach(function (item, j) {
        var selected = j === i;
        if (!selected && item.slide.contains(document.activeElement)) track.focus({ preventScroll: true });
        item.slide.inert = !selected;
        item.slot.setEnabled(selected);
        item.button.setAttribute('aria-pressed', String(selected));
      });
      warmNeighbors(i);
      prev.disabled = false;
      next.disabled = false;
      count.textContent = (i + 1) + ' / ' + slides.length;
      status.textContent = SCENES[i].label + ', ' + count.textContent;
      var button = slides[i].button, left = button.offsetLeft - index.scrollLeft;
      if (left < 0 || left + button.offsetWidth > index.clientWidth) {
        index.scrollTo({ left: button.offsetLeft - (index.clientWidth - button.offsetWidth) / 2, behavior: 'instant' });
      }
    }
    function go(i, instant, isAuto) {
      var target = ((i % slides.length) + slides.length) % slides.length;
      navLockUntil = instant || REDUCED ? 0 : Date.now() + 650;
      clearTimeout(settleTimer);
      if (isAuto) slides[target].slot.resetTime();
      slides[target].slot.preload(slides[target].slot.getDesiredIdx(), 'auto');
      track.scrollTo({ left: slides[target].slide.offsetLeft, behavior: instant || REDUCED ? 'instant' : 'smooth' });
      activate(target, isAuto);
    }
    function settle() {
      if (Date.now() < navLockUntil) return;
      var i = Math.max(0, Math.min(slides.length - 1, Math.round(track.scrollLeft / track.clientWidth)));
      activate(i, false);
    }
    track.addEventListener('scroll', function () {
      clearTimeout(settleTimer);
      settleTimer = setTimeout(settle, 160);
    }, { passive: true });
    if ('onscrollend' in track) {
      track.addEventListener('scrollend', function () {
        if (Date.now() < navLockUntil && active >= 0 && Math.abs(track.scrollLeft - slides[active].slide.offsetLeft) > 8) return;
        navLockUntil = 0;
        clearTimeout(settleTimer);
        settle();
      });
    }
    track.addEventListener('mouseenter', function () { galleryHovered = true; });
    track.addEventListener('mouseleave', function () { galleryHovered = false; });

    if ('IntersectionObserver' in window) {
      new IntersectionObserver(function (entries) {
        entries.forEach(function (entry) { galleryVisible = entry.isIntersecting; });
      }, { threshold: 0.2 }).observe(gallery);
    }

    setInterval(function () {
      if (!autoEnabled || !galleryVisible || document.hidden || galleryHovered || advanceQueued || active < 0) return;
      if (Date.now() < navLockUntil) return;
      var curSlot = slides[active].slot;
      if (curSlot.isPaused() || curSlot.isManualSwipe()) return;
      var v = curSlot.getVideo();
      if (!v || v.paused || !isFinite(v.duration) || v.duration <= 0) return;
      var t = v.currentTime;
      var elapsed = (Date.now() - slideStartedAt) / 1000;
      var maxCycle = Math.min(v.duration - 0.15, 11.2);
      var looped = t < lastVideoTime - 1.0 && elapsed > 3.5;
      var reachedCap = t >= maxCycle && elapsed > 5.0;
      lastVideoTime = t;
      if (looped || reachedCap) {
        advanceQueued = true;
        setTimeout(function () {
          if (autoEnabled && galleryVisible && !document.hidden && !galleryHovered && !curSlot.isPaused() && !curSlot.isManualSwipe()) {
            go(active + 1, false, true);
          } else {
            advanceQueued = false;
          }
        }, 650);
      }
    }, 250);

    prev.addEventListener('click', function () { go(active - 1); });
    next.addEventListener('click', function () { go(active + 1); });
    prev.addEventListener('mouseenter', function () {
      var pi = (active - 1 + slides.length) % slides.length;
      slides[pi].slot.preload(slides[pi].slot.getDesiredIdx(), 'auto');
    });
    next.addEventListener('mouseenter', function () {
      var ni = (active + 1) % slides.length;
      slides[ni].slot.preload(slides[ni].slot.getDesiredIdx(), 'auto');
    });
    gallery.addEventListener('keydown', function (e) {
      if (e.altKey || e.ctrlKey || e.metaKey || e.target.tagName === 'VIDEO') return;
      var field = e.target.closest('.views button');
      if (field && (e.key === 'ArrowRight' || e.key === 'ArrowLeft')) {
        e.preventDefault();
        var fields = Array.from(field.parentElement.children);
        var neighbor = fields[(fields.indexOf(field) + (e.key === 'ArrowRight' ? 1 : -1) + fields.length) % fields.length];
        neighbor.focus(); neighbor.click();
        return;
      }
      var i = { ArrowRight: active + 1, ArrowLeft: active - 1, Home: 0, End: slides.length - 1 }[e.key];
      if (i === undefined) return;
      e.preventDefault();
      go(i);
      if (index.contains(e.target)) slides[((i % slides.length) + slides.length) % slides.length].button.focus({ preventScroll: true });
    });
    var key = new URLSearchParams(location.search).get('scene');
    var first = slides.findIndex(function (item) { return item.key === key; });
    go(Math.max(first, 0), true);
    var lastWidth = track.clientWidth;
    if (window.ResizeObserver) new ResizeObserver(function () {
      if (track.clientWidth !== lastWidth) {
        lastWidth = track.clientWidth;
        go(active, true);
      }
    }).observe(track);
  })();

  function buildStudy(root, cfg) {
    var keys = ['rgb', 'temp', 'phase'];
    var sourceSlots = cfg.variants.map(function (source) {
      var column = el('div', 'study-column');
      var paths = keys.map(function (k) { return source.dir + '/' + k + '.mp4'; });
      var labels = keys.map(function (k) { return source.label + ' — ' + KINDS[k]; });
      var slot = makeMultiViewSlot(paths, labels, { fixedAspect: true });
      column.appendChild(el('h4', null, source.label));
      column.appendChild(slot.root);
      column.appendChild(el('p', null, source.text));
      root.querySelector('.study-grid').appendChild(column);
      return slot;
    });
    var bar = el('div', 'viewbar'), buttons = el('div', 'tabs views'), key = el('div', 'legend-inline');
    buttons.setAttribute('role', 'group');
    buttons.setAttribute('aria-label', cfg.title + ' view');
    bar.appendChild(buttons);
    bar.appendChild(key);
    root.insertBefore(bar, root.querySelector('.study-grid'));

    var activeView = 0;
    makeTabs(
      buttons,
      keys.map(function (k) { return KINDS[k]; }),
      function (index) {
        if (index === activeView) return;
        activeView = index;
        buttons.style.setProperty('--selected', index);
        key.innerHTML = LEGENDS[keys[index]] || '';
        sourceSlots.forEach(function (slot) { slot.selectView(index); });
      },
      function (index) {
        sourceSlots.forEach(function (slot) { slot.preload(index); });
      }
    );
    syncMultiGroup(sourceSlots);
  }
  ['sources', 'materials'].forEach(function (id) { buildStudy(document.getElementById(id), SHOWCASES[id]); });

  /* ------------------------------------------------------------------ inverse physics */
  var inverse = document.querySelector('.inverse-videos');
  var kittyViews = [['gt', 'Captured video'], ['fit', 'Fitted simulation'], ['cf', 'Counterfactual (+10 °C)']];
  var kittySlots = kittyViews.map(function (view) {
    var slot = makeSlot(view[1], { wide: true, fixedAspect: true });
    inverse.appendChild(slot.root);
    slot.video.setAttribute('aria-label', view[1]);
    slot.set('videos/real_inverse/kitty/' + view[0] + '.mp4');
    return slot;
  });
  syncGroup(kittySlots);

  /* ------------------------------------------------------------------ comparison grid */
  (function () {
    var root = document.getElementById('compare');
    if (!root) return;
    var grid = root.querySelector('.grid'), prompt = root.querySelector('.prompt');
    var inputFig = el('figure', 'vslot'), inputFrame = el('div', 'vframe wide ready'), inputImg = el('img', 'still');
    inputFrame.appendChild(inputImg);
    inputFig.appendChild(inputFrame); inputFig.appendChild(el('figcaption', null, 'Input image'));
    grid.appendChild(inputFig);
    var slots = METHODS.map(function (m) {
      var s = makeSlot(m[1], { wide: true, fixedAspect: true, cls: m[0] === 'ours' ? 'ours' : '' });
      grid.appendChild(s.root); return s;
    });
    linkPauseGroup(slots);
    function show(i) {
      var sc = COMPARE[i], dir = 'videos/real_sim/' + sc.key + '/';
      inputImg.src = dir + 'input.jpg'; inputImg.alt = 'First frame of the ' + sc.label + ' scene';
      var have = sc.models || METHODS.map(function (m) { return m[0]; });
      METHODS.forEach(function (m, j) {
        var on = have.indexOf(m[0]) >= 0;
        slots[j].root.style.display = on ? '' : 'none';
        if (on) {
          slots[j].setPaused(REDUCED);
          slots[j].set(dir + m[0] + '.mp4');
        }
      });
      prompt.innerHTML = '';
      if (sc.prompt) {
        prompt.appendChild(el('span', 'prompt-label', 'Prompt given to video models:'));
        prompt.appendChild(document.createTextNode(' “' + sc.prompt + '”'));
      } else if (sc.note) {
        prompt.textContent = sc.note;
      }
    }
    makeTabs(root.querySelector('.tabs'), COMPARE.map(function (s) { return s.label; }), show);
    show(0);
  })();

  /* ------------------------------------------------------------------ environment-light widget */
  (function () {
    var root = document.getElementById('env');
    if (!root) return;
    // The three simulated states: the environment map rotated about the vertical axis by PHI degrees.
    var PHI = [0, 60, 150], DIRS = ['videos/envmap/rot000', 'videos/envmap/rot060', 'videos/envmap/rot150'];
    // Dominant light direction at 0 degrees (weighted mean of the solver's radiation samples) and the render camera.
    var L0 = [0.5687, -0.6815, 0.4605];
    var M = [[0.99866, -0.002418, 0.051687, 0.248082], [0.051744, 0.046671, -0.997569, -4.359182], [0, 0.998907, 0.046733, 0.931332]];
    var RES = 1024, F = 50 / 36 * RES;
    var BBMIN = [-0.6011, -0.4912, -0.0505], BBMAX = [0.4604, 0.6673, 1.1930];
    var C = [0, 1, 2].map(function (i) { return (BBMIN[i] + BBMAX[i]) / 2; });
    var R = 0.5 * Math.hypot(BBMAX[0] - BBMIN[0], BBMAX[1] - BBMIN[1], BBMAX[2] - BBMIN[2]);
    var VIEW = [-M[0][2], -M[1][2], -M[2][2]];

    function project(p) {                      // world -> pixel (Blender camera: -Z forward, +Y up)
      var d = [p[0] - M[0][3], p[1] - M[1][3], p[2] - M[2][3]], c = [0, 0, 0];
      for (var i = 0; i < 3; i++) c[i] = M[0][i] * d[0] + M[1][i] * d[1] + M[2][i] * d[2];
      return [RES / 2 + F * c[0] / -c[2], RES / 2 - F * c[1] / -c[2]];
    }
    function cross(a, b) { return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]; }
    function norm(a) { var l = Math.hypot(a[0], a[1], a[2]); return [a[0] / l, a[1] / l, a[2] / l]; }
    function along(o, d, s) { return [o[0] + d[0] * s, o[1] + d[1] * s, o[2] + d[2] * s]; }
    function azim(v) { return Math.atan2(v[1], v[0]) * 180 / Math.PI; }
    function panoUV(v) {                       // Cycles equirect: u = 0.5 - azimuth / 2pi, v from the top
      var u = (((0.5 - Math.atan2(v[1], v[0]) / (2 * Math.PI)) % 1) + 1) % 1;
      return [u, 0.5 - Math.atan2(v[2], Math.hypot(v[0], v[1])) / Math.PI];
    }

    var media = root.querySelector('.vrow');
    var rgb = makeSlot('RGB', { fixedAspect: true }), temp = makeSlot('Temperature', { fixedAspect: true });
    media.appendChild(rgb.root); media.appendChild(temp.root);
    rgb.video.loop = false; temp.video.loop = false;
    syncGroup([rgb, temp]);

    var SVG = 'http://www.w3.org/2000/svg';
    var arrowSvg = document.createElementNS(SVG, 'svg'), arrows = [];
    arrowSvg.setAttribute('class', 'env-arrows');
    arrowSvg.setAttribute('viewBox', '0 0 1024 1024');
    arrowSvg.setAttribute('aria-hidden', 'true');
    rgb.frame.appendChild(arrowSvg);
    for (var k = 0; k < 3; k++) {
      var a = { o: document.createElementNS(SVG, 'line'), i: document.createElementNS(SVG, 'line'), h: document.createElementNS(SVG, 'polygon') };
      a.o.setAttribute('class', 'o'); a.i.setAttribute('class', 'i');
      arrowSvg.appendChild(a.o); arrowSvg.appendChild(a.h); arrowSvg.appendChild(a.i); arrows.push(a);
    }
    var pano = document.getElementById('env-pano'), panoSun = document.getElementById('env-pano-sun'), panoCam = document.getElementById('env-pano-cam');
    var compassSun = document.getElementById('env-compass-sun'), compassCam = document.getElementById('env-compass-cam');
    var readout = document.getElementById('env-readout');
    // The strip shows a horizontal band of the 2:1 panorama: full width, PANO_H of its height, starting at PANO_TOP.
    var PANO_ASPECT = 0.26 * 2, PANO_TOP = 0.38 * (1 - PANO_ASPECT);
    function panoXY(uv) { return [uv[0] * 1000, (uv[1] - PANO_TOP) / PANO_ASPECT * 300]; }
    // Compass: top view with the camera fixed at the bottom looking up.
    var camAz = azim(VIEW);
    function compassAngle(az) { return -(az - camAz); }      // azimuth is counter-clockwise seen from above, SVG angles are clockwise
    compassCam.setAttribute('transform', 'rotate(' + compassAngle(camAz + 180) + ')');
    var cuv = panoXY(panoUV(VIEW));
    var ROUND = 0.26 * 1000 / 300;                             // undo the non-uniform viewBox stretch so markers stay round
    panoCam.setAttribute('transform', 'translate(' + cuv[0] + ' ' + cuv[1] + ') scale(' + ROUND + ' 1)');

    function draw(phi) {
      var r = phi * Math.PI / 180, cs = Math.cos(r), sn = Math.sin(r);
      var L = [cs * L0[0] - sn * L0[1], sn * L0[0] + cs * L0[1], L0[2]];
      // three parallel rays arriving at the object
      var up = norm(cross(L, cross([0, 0, 1], L))), side = cross(L, up);
      [-0.2, 0, 0.2].forEach(function (off, i) {
        var o = along(C, side, off * R * 2), t = project(along(o, L, R * 1.75)), h = project(along(o, L, R * 1.12));
        var dx = h[0] - t[0], dy = h[1] - t[1], len = Math.hypot(dx, dy) || 1, ux = dx / len, uy = dy / len;
        var hl = Math.min(34, len * 0.6), bx = h[0] - ux * hl, by = h[1] - uy * hl, w = hl * 0.55;
        ['o', 'i'].forEach(function (key) {
          var ln = arrows[i][key];
          ln.setAttribute('x1', t[0]); ln.setAttribute('y1', t[1]); ln.setAttribute('x2', bx); ln.setAttribute('y2', by);
        });
        arrows[i].h.setAttribute('points', h[0] + ',' + h[1] + ' ' + (bx - uy * w) + ',' + (by + ux * w) + ' ' + (bx + uy * w) + ',' + (by - ux * w));
      });
      // panorama: rotating the environment by +phi shifts the image left by phi / 360 of its width
      pano.style.backgroundPositionX = (-(phi / 360) * pano.clientWidth) + 'px';
      var s = panoXY(panoUV(L));
      panoSun.setAttribute('transform', 'translate(' + s[0] + ' ' + s[1] + ') scale(' + ROUND + ' 1)');
      compassSun.setAttribute('transform', 'rotate(' + compassAngle(azim(L)) + ')');
      readout.textContent = 'environment rotated ' + Math.round(((phi % 360) + 360) % 360) + '°';
    }

    var state = 0, phi = 0, animation, advance;
    var buttons = root.querySelector('.tabs');
    function select(next) {
      cancelAnimationFrame(animation);
      clearTimeout(advance);
      state = next;
      var from = phi, turn = (PHI[next] - from + 360) % 360;
      var start = performance.now(), duration = REDUCED || !turn ? 0 : 500 + 6 * turn;
      function step(now) {
        var progress = duration ? Math.min(1, (now - start) / duration) : 1;
        var eased = progress < 0.5 ? 2 * progress * progress : 1 - Math.pow(-2 * progress + 2, 2) / 2;
        phi = (from + turn * eased) % 360;
        draw(phi);
        if (progress < 1) {
          animation = requestAnimationFrame(step);
        } else {
          rgb.set(DIRS[next] + '/rgb.mp4');
          temp.set(DIRS[next] + '/temp.mp4');
        }
      }
      step(start);
    }
    var tabBtns = makeTabs(buttons, PHI.map(function (v) { return v + '°'; }), select);
    rgb.video.addEventListener('ended', function () {
      if (REDUCED) return;
      advance = setTimeout(function () {
        var rect = rgb.frame.getBoundingClientRect();
        if (!document.hidden && rect.bottom > 0 && rect.top < innerHeight)
          tabBtns[(state + 1) % PHI.length].click();
      }, 900);
    });
    window.addEventListener('resize', function () { draw(phi); });
    select(0);
  })();

  /* ------------------------------------------------------------------ BibTeX copy */
  (function () {
    var btn = document.getElementById('copy-bibtex');
    var code = document.querySelector('#bibtex pre code');
    if (!btn || !code) return;
    var label = btn.querySelector('span'), timer;
    function markCopied() {
      clearTimeout(timer);
      btn.classList.add('copied');
      if (label) label.textContent = 'Copied';
      timer = setTimeout(function () {
        btn.classList.remove('copied');
        if (label) label.textContent = 'Copy';
      }, 2000);
    }
    btn.addEventListener('click', function () {
      var text = code.textContent;
      if (navigator.clipboard && navigator.clipboard.writeText) {
        navigator.clipboard.writeText(text).then(markCopied, fallbackCopy);
      } else {
        fallbackCopy();
      }
      function fallbackCopy() {
        var ta = document.createElement('textarea');
        ta.value = text;
        ta.setAttribute('readonly', '');
        ta.style.position = 'fixed';
        ta.style.opacity = '0';
        document.body.appendChild(ta);
        ta.select();
        try { document.execCommand('copy'); markCopied(); } catch (_) {}
        document.body.removeChild(ta);
      }
    });
  })();

  /* ------------------------------------------------------------------ left sidebar nav */
  (function () {
    var nav = document.querySelector('.sidenav');
    if (!nav) return;
    var links = Array.prototype.slice.call(nav.querySelectorAll('a'));
    var sections = links.map(function (a) { return document.querySelector(a.getAttribute('href')); }).filter(Boolean);
    if (!sections.length) return;
    function updateActive() {
      var y = window.scrollY + Math.min(180, window.innerHeight * 0.28);
      var current = sections[0].id;
      for (var i = 0; i < sections.length; i++) {
        if (sections[i].offsetTop <= y) current = sections[i].id;
      }
      if (window.innerHeight + window.scrollY >= document.documentElement.scrollHeight - 40) {
        current = sections[sections.length - 1].id;
      }
      links.forEach(function (a) {
        a.classList.toggle('active', a.getAttribute('href') === '#' + current);
      });
    }
    window.addEventListener('scroll', updateActive, { passive: true });
    window.addEventListener('resize', updateActive, { passive: true });
    updateActive();
  })();
})();
