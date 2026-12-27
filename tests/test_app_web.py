"""Tests de la app web (index.html) en un navegador sin ventana.

Necesitan Playwright y un Chromium, Edge o Chrome ya instalados; si no estan,
se saltean. El control de que las dos copias de la app no se separen no necesita
nada.
"""

import functools
import json
import re
import threading
import unittest
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np

from azarium.sorteos import LOTO, QUINIELA, Historico
from azarium.sorteos import analisis as A
from azarium.sorteos.fuentes import generar_sintetico

RAIZ = Path(__file__).resolve().parent.parent

try:
    from playwright.sync_api import sync_playwright
except ImportError:  # pragma: no cover
    sync_playwright = None


class DosCopiasTests(unittest.TestCase):
    def test_app_azarium_es_index_sin_la_pwa(self):
        index = (RAIZ / "index.html").read_text(encoding="utf-8")
        index = re.sub(r'<meta name="viewport".*?<meta name="mobile-web-app-capable"[^\n]*\n',
                       "", index, flags=re.S)
        index = re.sub(r"<script>\n  // Habilita.*?</script>\n", "", index, flags=re.S)
        copia = (RAIZ / "app" / "azarium.html").read_text(encoding="utf-8")
        self.assertEqual(index, copia)


class _Silencioso(SimpleHTTPRequestHandler):
    # Como GitHub Pages: la app no declara <meta charset>.
    extensions_map = {**SimpleHTTPRequestHandler.extensions_map,
                      ".html": "text/html; charset=utf-8"}

    def log_message(self, *args):
        pass


class AppWebBase(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if sync_playwright is None:
            raise unittest.SkipTest("sin playwright")
        cls._pw = sync_playwright().start()
        cls.navegador = None
        for canal in (None, "msedge", "chrome"):
            try:
                extra = {"channel": canal} if canal else {}
                cls.navegador = cls._pw.chromium.launch(headless=True, **extra)
                break
            except Exception:
                continue
        if cls.navegador is None:
            cls._pw.stop()
            raise unittest.SkipTest("sin navegador para playwright")
        handler = functools.partial(_Silencioso, directory=str(RAIZ))
        cls.servidor = ThreadingHTTPServer(("127.0.0.1", 0), handler)
        threading.Thread(target=cls.servidor.serve_forever, daemon=True).start()
        cls.url = f"http://127.0.0.1:{cls.servidor.server_address[1]}/index.html"

    @classmethod
    def tearDownClass(cls):
        cls.navegador.close()
        cls._pw.stop()
        cls.servidor.shutdown()
        cls.servidor.server_close()

    def abrir(self, previo=None):
        """Pagina nueva con almacenamiento limpio. `previo` corre antes de la app."""
        ctx = self.navegador.new_context(service_workers="block", accept_downloads=True)
        self.addCleanup(ctx.close)
        if previo:
            ctx.add_init_script(previo)
        pagina = ctx.new_page()
        self.errores = []
        pagina.on("pageerror", lambda e: self.errores.append(str(e)))
        pagina.goto(self.url)
        return pagina

    def tearDown(self):
        self.assertEqual(getattr(self, "errores", []), [])

    def analizar(self, pagina, juego, texto):
        pagina.click("#tab-sorteos")
        pagina.select_option("#q-juego", juego)
        pagina.evaluate("t => { document.getElementById('q-texto').closest('details').open = true;"
                        " document.getElementById('q-texto').value = t; }", texto)
        pagina.click("#btn-q-cargar")
        pagina.wait_for_function("document.getElementById('q-progreso').textContent === ''"
                                 " && !document.getElementById('btn-analizar').disabled")
        return pagina.inner_text("#q-salida")


def _texto(filas):
    return "\n".join(",".join(str(int(v)) for v in f) for f in filas)


def _crear_mesa(pagina, nombre="Mesa de prueba"):
    pagina.click("#tab-mesas")
    pagina.fill("#f-nombre", nombre)
    pagina.click("#btn-guardar-mesa")
    pagina.click("#tab-mesa")


def _abrir_detalle(pagina, id_adentro):
    pagina.evaluate("id => document.getElementById(id).closest('details').open = true",
                    id_adentro)


class DescargasTests(AppWebBase):
    def test_csv_y_respaldo_bajan_un_archivo(self):
        pagina = self.abrir()
        _crear_mesa(pagina)
        for numero in ("17", "0", "34"):
            pagina.click(f'#mesa button[data-c="{numero}"]')
        _abrir_detalle(pagina, "btn-io-descargar")
        with pagina.expect_download() as info:
            pagina.click("#btn-io-descargar")
        self.assertEqual(info.value.suggested_filename, "Mesa_de_prueba.csv")
        self.assertEqual(Path(info.value.path()).read_text(encoding="utf-8"),
                         "tirada\n17\n0\n34\n")

        pagina.click("#tab-mesas")
        _abrir_detalle(pagina, "btn-respaldo-bajar")
        with pagina.expect_download() as info:
            pagina.click("#btn-respaldo-bajar")
        datos = json.loads(Path(info.value.path()).read_text(encoding="utf-8"))
        mesa = next(m for m in datos["mesas"] if m["nombre"] == "Mesa de prueba")
        self.assertEqual(mesa["tiradas"], ["17", "0", "34"])
        self.assertNotIn("copiá el texto", pagina.inner_text("#respaldo-estado"))
        self.assertNotIn("archivo local", pagina.inner_text("#estado-guardado"))

    def test_dentro_de_claude_usa_la_plataforma(self):
        pagina = self.abrir("""
          window.guardados = [];
          window.claude = {use: async cosa => cosa === "downloads"
            ? {save: async d => window.guardados.push(d)} : {}};
        """)
        _crear_mesa(pagina)
        pagina.click("#tab-mesas")
        _abrir_detalle(pagina, "btn-respaldo-bajar")
        pagina.click("#btn-respaldo-bajar")
        pagina.wait_for_function("window.guardados.length === 1")
        self.assertEqual(pagina.evaluate("window.guardados[0].filename"),
                         "azarium-respaldo.json")
        self.assertIn("cuenta de Claude", pagina.inner_text("#estado-guardado"))

    def test_sin_descargas_en_claude_queda_el_texto(self):
        pagina = self.abrir("window.claude = {use: async () => null};")
        _crear_mesa(pagina)
        pagina.click("#tab-mesas")
        _abrir_detalle(pagina, "btn-respaldo-bajar")
        pagina.click("#btn-respaldo-bajar")
        pagina.wait_for_function("document.getElementById('respaldo-texto').value !== ''")
        self.assertIn("copiá el texto", pagina.inner_text("#respaldo-estado"))


class SorteosWebTests(AppWebBase):
    def test_loto_sin_pagos_inventados(self):
        pagina = self.abrir()
        h = generar_sintetico(LOTO, 500, semilla=5)
        salida = self.analizar(pagina, "loto", _texto(np.sort(h.resultados, axis=1)))
        self.assertIn("no tiene la tabla de premios de Loto", salida)
        self.assertIn("Tasa de acierto".upper(), salida.upper())
        self.assertNotIn("se queda con el", salida)
        self.assertNotIn("Retorno teórico", salida)
        self.assertFalse(pagina.is_visible("#q-modalidad"))
        pagina.select_option("#q-juego", "quiniela")
        self.assertTrue(pagina.is_visible("#q-modalidad"))

    def test_quiniela_sigue_con_retorno(self):
        pagina = self.abrir()
        h = generar_sintetico(QUINIELA, 500, semilla=5)
        salida = self.analizar(pagina, "quiniela", _texto(h.resultados))
        self.assertIn("se queda con el 30%", salida)

    def test_quiniela_de_cuatro_cifras(self):
        pagina = self.abrir()
        texto = "2026-01-02, 1234, 0007, 345\n2026-01-03, 9900, 7, 45"
        filas = pagina.evaluate("t => parsearSorteos(t, JUEGOS.quiniela).filas", texto)
        self.assertEqual(filas, [[34, 7, 45], [0, 7, 45]])
        salida = self.analizar(pagina, "quiniela", texto)
        self.assertIn("se usaron las dos últimas", salida)
        self.assertIn("se usaron las dos últimas", pagina.inner_text("#q-estado"))
        self.assertNotIn("datos simulados", salida)

    def test_rango_y_columnas_raras(self):
        pagina = self.abrir()
        probar = ("([j, t]) => { try { parsearSorteos(t, JUEGOS[j]); return 'ok'; }"
                  " catch (e) { return e.message; } }")
        self.assertIn("fuera del rango", pagina.evaluate(probar, ["quiniela", "1, 200"]))
        self.assertIn("fuera del rango", pagina.evaluate(probar, ["loto", "1234,1,2,3,4,5"]))
        self.assertIn("repetidos", pagina.evaluate(probar, ["loto", "1,2,3,4,5,5"]))
        sorteos = "\n".join(f"{5100 + i};{1111 * (i % 7):04d};2222" for i in range(10))
        self.assertIn("número de sorteo", pagina.evaluate(probar, ["quiniela", sorteos]))

    def test_el_ejemplo_avisa_que_es_simulado(self):
        pagina = self.abrir()
        pagina.click("#tab-sorteos")
        self.assertTrue(pagina.is_visible("#q-texto"))
        for boton in ("#btn-analizar", "#btn-demo-sesgo"):
            self.assertIn("simulado", pagina.inner_text(boton).lower())
            pagina.click(boton)
            pagina.wait_for_selector("#q-salida .aviso-caja")
            pagina.wait_for_function("!document.getElementById('btn-analizar').disabled")
            self.assertIn("Ejemplo con datos simulados", pagina.inner_text("#q-salida"))

    def test_mismos_numeros_que_python(self):
        pagina = self.abrir()
        casos = []
        for juego, clave in ((LOTO, "loto"), (QUINIELA, "quiniela")):
            h = generar_sintetico(juego, 600, semilla=9)
            casos.append((juego, clave, Historico(juego, resultados=np.sort(h.resultados, axis=1))))
        for juego, clave, h in casos:
            js = pagina.evaluate(
                "([k, filas]) => bateriaSorteos({juego: JUEGOS[k], filas}).map(r => [r.stat, r.p])",
                [clave, h.resultados.tolist()])
            for (stat, p), py in zip(js, A.bateria(h)):
                with self.subTest(juego=clave, test=py.nombre):
                    self.assertAlmostEqual(stat, py.estadistico, places=6)
                    self.assertAlmostEqual(p, py.p_valor, places=5)
                    self.assertGreater(p, 0.01)
            num = pagina.evaluate(
                "([k, filas]) => porNumero({juego: JUEGOS[k], filas}).map(f => [f.z, f.p])",
                [clave, h.resultados.tolist()])
            for (z, p), py in zip(num, A.por_numero(h)):
                self.assertAlmostEqual(z, py.desvio_z, places=6)
                self.assertAlmostEqual(p, py.p_valor, places=6)


if __name__ == "__main__":
    unittest.main()
