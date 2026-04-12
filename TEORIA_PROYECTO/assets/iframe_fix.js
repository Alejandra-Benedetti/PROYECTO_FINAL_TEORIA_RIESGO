/* ============================================================
   RiskLabUSTA — Corrección automática dentro del iframe
   Dash carga este archivo desde /assets/ automáticamente.
   ============================================================ */
(function () {
  'use strict';

  var EN_IFRAME = (window.self !== window.top);

  /* ── 1. Ocultar sidebar y quitar márgenes cuando se está en iframe ── */
  function ocultarSidebar() {
    var sb = document.getElementById('sidebar');
    var pc = document.getElementById('page-content');
    if (sb) {
      sb.style.display = 'none';
    }
    if (pc) {
      pc.style.marginLeft = '0';
      pc.style.padding    = '12px 16px';
    }
  }

  /* ── 2. Preservar query params en todos los links del sidebar ── */
  function fijarQueryParams() {
    var qs = window.location.search;
    if (!qs) return;
    document.querySelectorAll('a[href]').forEach(function (a) {
      var h = a.getAttribute('href');
      if (h && h.startsWith('/') && !h.includes('?')) {
        a.setAttribute('href', h + qs);
      }
    });
  }

  /* ── 3. Interceptar clicks en links para no perder query params ── */
  function interceptarClicks() {
    document.addEventListener('click', function (e) {
      var a = e.target.closest('a[href]');
      if (!a) return;
      var h = a.getAttribute('href');
      if (h && h.startsWith('/') && !h.includes('?')) {
        var qs = window.location.search;
        if (qs) {
          e.preventDefault();
          window.location.href = h + qs;
        }
      }
    }, true);
  }

  if (EN_IFRAME) {
    /* Ejecutar al cargar DOM */
    if (document.readyState === 'loading') {
      document.addEventListener('DOMContentLoaded', function () {
        ocultarSidebar();
        fijarQueryParams();
        interceptarClicks();
      });
    } else {
      ocultarSidebar();
      fijarQueryParams();
      interceptarClicks();
    }

    /* Re-ejecutar periódicamente para capturar re-renders de Dash */
    setInterval(function () {
      ocultarSidebar();
      fijarQueryParams();
    }, 600);
  }
})();
