(() => {
  const device = document.documentElement.dataset.device;
  const choices = document.querySelectorAll('.os-choice button');
  function select(platform) {
    for (const button of choices) {
      const active = button.dataset.os === platform;
      button.setAttribute('aria-pressed', String(active));
      document.getElementById(button.dataset.os).hidden = !active;
    }
  }
  for (const button of choices) button.addEventListener('click', () => select(button.dataset.os));
  function fromLocation() {
    const target = location.hash.slice(1);
    if (target === 'windows' || target === 'mac') select(target);
    else select(device === 'mac' ? 'mac' : 'windows');
  }
  fromLocation();
  window.addEventListener('hashchange', () => {
    if (['#windows', '#mac'].includes(location.hash)) fromLocation();
  });
  if (device === 'mobile') {
    document.querySelectorAll('[data-installer]').forEach(link => link.removeAttribute('href'));
  }
})();
