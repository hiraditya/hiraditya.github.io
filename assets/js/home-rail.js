/*
 * Scroll the home page's rail of recent posts by most of its visible width
 * when a previous or next button is pressed. The rail also scrolls by touch,
 * trackpad and keyboard without this script.
 */
document.querySelectorAll('[data-rail]').forEach(function (button) {
  button.addEventListener('click', function () {
    var rail = document.getElementById(button.dataset.rail);
    if (!rail) {
      return;
    }
    var step = rail.clientWidth * 0.8 * Number(button.dataset.dir);
    var reduce = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
    rail.scrollBy({ left: step, behavior: reduce ? 'auto' : 'smooth' });
  });
});
