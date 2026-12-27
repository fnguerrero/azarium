"""Loto y Quini 6 no se analizan como quiniela: sin pagos inventados y sin
falsos rechazos porque las filas vengan ordenadas de menor a mayor."""

import tempfile
import unittest
from pathlib import Path

import numpy as np

from azarium.sorteos import LOTO, QUINI6, QUINIELA, Historico
from azarium.sorteos import analisis as A
from azarium.sorteos import backtest as B
from azarium.sorteos.fuentes import cargar, generar_sintetico


def _ordenado(juego, sorteos=2000, semilla=5):
    h = generar_sintetico(juego, sorteos, semilla=semilla)
    return Historico(juego, fechas=h.fechas, resultados=np.sort(h.resultados, axis=1))


class ControlNegativoFilasOrdenadasTests(unittest.TestCase):
    def test_la_bateria_no_rechaza_el_azar(self):
        for juego in (LOTO, QUINI6, QUINIELA):
            h = _ordenado(juego)
            self.assertTrue(h.filas_ordenadas)
            for r in A.bateria(h):
                with self.subTest(juego=juego.nombre, test=r.nombre):
                    self.assertFalse(np.isnan(r.p_valor), r.detalle)
                    self.assertGreater(r.p_valor, 0.01, r.detalle)

    def test_la_autocorrelacion_es_entre_sorteos(self):
        h = _ordenado(LOTO)
        self.assertFalse(A.acf_por_bolilla(h))
        acf, banda = A.autocorrelacion(h)
        self.assertAlmostEqual(banda, 1.959964 / np.sqrt(h.n_sorteos), places=9)
        self.assertLess(np.abs(acf).max(), 3 * banda)

    def test_el_serial_detecta_que_se_repiten_numeros(self):
        # Control positivo: cada sorteo arrastra tres numeros del anterior.
        rng = np.random.default_rng(1)
        filas = [sorted(rng.choice(42, 6, replace=False))]
        for _ in range(400):
            previos = rng.choice(filas[-1], 3, replace=False)
            resto = rng.choice(np.setdiff1d(np.arange(42), filas[-1]), 3, replace=False)
            filas.append(sorted(np.concatenate([previos, resto])))
        r = A.test_serial(Historico(LOTO, resultados=np.array(filas)))
        self.assertLess(r.p_valor, 1e-10)


class SinReposicionTests(unittest.TestCase):
    def test_la_varianza_es_la_de_los_sorteos(self):
        h = generar_sintetico(LOTO, 1000, semilla=3)
        self.assertEqual(A.ensayos_por_numero(h), (1000, 6 / 42))
        fila = A.por_numero(h)[0]
        esp = 1000 * 6 / 42
        self.assertAlmostEqual(fila.esperado, esp)
        self.assertAlmostEqual(fila.desvio_z,
                               (fila.observado - esp) / np.sqrt(esp * (1 - 6 / 42)))
        obs = h.frecuencias().astype(float)
        crudo = ((obs - obs.mean()) ** 2 / obs.mean()).sum()
        self.assertAlmostEqual(A.chi2_uniformidad(h).estadistico, crudo * 41 / 36)

    def test_con_reposicion_no_cambia(self):
        h = generar_sintetico(QUINIELA, 200, semilla=3)
        self.assertEqual(A.ensayos_por_numero(h), (4000, 0.01))


class PagosTests(unittest.TestCase):
    def test_loto_no_tiene_retorno_teorico_ni_cabeza(self):
        for juego in (LOTO, QUINI6):
            h = generar_sintetico(juego, 120, semilla=8)
            for modalidad in ("cabeza", "a20"):
                with self.assertRaisesRegex(ValueError, "tabla de premios"):
                    B.esperanza_teorica(h, modalidad)
            with self.assertRaisesRegex(ValueError, "tabla de premios"):
                B.comparar(h, calentamiento=100, modalidad="cabeza")
            for r in B.comparar(h, calentamiento=100, modalidad="a20"):
                self.assertEqual(r.apuestas, 20)
                self.assertTrue(np.isnan(r.retorno))

    def test_quiniela_ordenada_no_tiene_cabeza(self):
        h = _ordenado(QUINIELA, 60)
        with self.assertRaisesRegex(ValueError, "cabeza"):
            B.comparar(h, calentamiento=30, modalidad="cabeza")
        self.assertIsNone(B.motivo_sin_pago(h, "a20"))

    def test_a20_necesita_los_veinte(self):
        h = Historico(QUINIELA, resultados=np.array([[5, 9, 1]] * 12))
        self.assertIn("necesita los 20", B.motivo_sin_pago(h, "a20"))
        self.assertIsNone(B.motivo_sin_pago(h, "cabeza"))


class NoAplicableTests(unittest.TestCase):
    def test_un_test_que_no_corrio_no_dice_que_sea_azar(self):
        h = generar_sintetico(LOTO, 10, semilla=2)
        sin_datos = [r for r in A.bateria(h) if np.isnan(r.p_valor)]
        self.assertTrue(sin_datos)
        for r in sin_datos:
            with self.subTest(test=r.nombre):
                self.assertEqual(r.lectura(), "No aplicable")
                self.assertFalse(r.significativo)

    def test_con_pocos_sorteos_la_autocorrelacion_no_rompe(self):
        for sorteos in (1, 2, 8):
            with self.subTest(sorteos=sorteos):
                acf, banda = A.autocorrelacion(generar_sintetico(LOTO, sorteos, semilla=2))
                self.assertEqual(len(acf), max(1, sorteos - 1))
                self.assertTrue(np.isfinite(acf).all())


class CsvTests(unittest.TestCase):
    def _cargar(self, texto, juego=QUINIELA):
        with tempfile.TemporaryDirectory() as d:
            ruta = Path(d) / "q.csv"
            ruta.write_text(texto, encoding="utf-8")
            return cargar(ruta, juego)

    def test_quiniela_de_cuatro_cifras_usa_las_dos_ultimas(self):
        # 345 y 7 son resultados a los que una planilla les comio los ceros.
        h = self._cargar("fecha,n1,n2,n3\n2026-01-02,1234,0007,345\n2026-01-03,9900,7,45\n")
        self.assertEqual(h.resultados.tolist(), [[34, 7, 45], [0, 7, 45]])
        self.assertIn("cuatro cifras", h.fuente)

    def test_sin_cuatro_cifras_el_rango_no_cambia(self):
        with self.assertRaisesRegex(ValueError, "fuera del rango"):
            self._cargar("n1,n2\n1,200\n")
        with self.assertRaisesRegex(ValueError, "fuera del rango"):
            self._cargar("n1,n2,n3,n4,n5,n6\n1234,1,2,3,4,5\n", LOTO)

    def test_columna_de_numero_de_sorteo(self):
        filas = "".join(f"{5100 + i},{1111 * (i % 7)},2222\n" for i in range(10))
        with self.assertRaisesRegex(ValueError, "numero de sorteo"):
            self._cargar("sorteo,n1,n2\n" + filas)

    def test_loto_no_admite_numeros_repetidos_en_un_sorteo(self):
        with tempfile.TemporaryDirectory() as d:
            ruta = Path(d) / "l.csv"
            ruta.write_text("n1,n2,n3,n4,n5,n6\n1,2,3,4,5,5\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "repetidos"):
                cargar(ruta, LOTO)


if __name__ == "__main__":
    unittest.main()
