/**
 * Renderiza escenas/video.html cuadro a cuadro (1920×1080, 30 fps) y lo entrega a ffmpeg.
 * Las escenas se sincronizan con la voz usando linea.json (lo genera voz/armar_voz.py).
 *
 *   node render.js --linea <linea.json> --video <salida.mp4>          → video sin audio
 *   node render.js --linea <linea.json> --cuadros 1.0,5.2 --dir <dir>  → PNG sueltos para revisar
 */
'use strict';
const fs = require('fs'), path = require('path'), { spawn } = require('child_process');
const { chromium } = require('playwright');

const args = Object.fromEntries(process.argv.slice(2).reduce((a, v, i, arr) => (v.startsWith('--') && a.push([v.slice(2), arr[i + 1]]), a), []));
const FPS = 30;
if (!args.linea || !(args.video || args.cuadros)) {
  console.error('Uso: node render.js --linea <linea.json> (--video <salida.mp4> | --cuadros t1,t2 --dir <carpeta>)');
  process.exit(2);
}

(async () => {
  const linea = JSON.parse(fs.readFileSync(path.resolve(args.linea), 'utf8'));
  const nav = await chromium.launch();
  const pag = await nav.newPage({ viewport: { width: 1920, height: 1080 }, deviceScaleFactor: 1 });
  const errores = [];
  pag.on('pageerror', e => errores.push(e.message));
  pag.on('requestfailed', r => errores.push('No se pudo cargar ' + r.url()));
  await pag.goto('file://' + path.join(__dirname, 'video.html'));
  await pag.evaluate(async (l) => {
    await document.fonts.ready;
    await Promise.all(Array.from(document.images).map(i => i.decode()));
    window.iniciar(l);
  }, linea);

  if (args.cuadros) {
    const dir = path.resolve(args.dir || 'cuadros');
    fs.mkdirSync(dir, { recursive: true });
    for (const t of args.cuadros.split(',').map(Number)) {
      await pag.evaluate(t => window.render(t), t);
      await pag.screenshot({ path: path.join(dir, `t${t.toFixed(2).padStart(6, '0')}.png`) });
    }
  } else {
    const total = Math.round(linea.duracion * FPS);
    const ff = spawn('ffmpeg', ['-v', 'error', '-y', '-f', 'image2pipe', '-framerate', String(FPS), '-c:v', 'mjpeg', '-i', '-',
      '-c:v', 'libx264', '-preset', 'medium', '-crf', '17', '-pix_fmt', 'yuv420p', '-r', String(FPS), path.resolve(args.video)],
      { stdio: ['pipe', 'inherit', 'inherit'] });
    const t0 = Date.now();
    for (let f = 0; f < total; f++) {
      await pag.evaluate(t => window.render(t), f / FPS);
      const buf = await pag.screenshot({ type: 'jpeg', quality: 95 });
      if (!ff.stdin.write(buf)) await new Promise(r => ff.stdin.once('drain', r));
      if (f % 300 === 0) console.log(`cuadro ${f}/${total} · ${((Date.now() - t0) / 1000).toFixed(0)} s`);
    }
    ff.stdin.end();
    const codigo = await new Promise(r => ff.on('close', r));
    if (codigo !== 0) errores.push('ffmpeg terminó con código ' + codigo);
  }
  await nav.close();
  if (errores.length) { console.error('Errores:', errores); process.exit(1); }
  console.log('listo');
})();
