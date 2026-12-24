"""El esquema de Supabase no puede tener vistas que salteen RLS.

Es un control estatico sobre el texto del SQL (no hace falta un Postgres): una
vista sin `security_invoker = true` corre con los permisos de su dueno y deja
leer, con la anon key, las filas de todos los usuarios.
"""

import re
import unittest
from pathlib import Path

ESQUEMA = Path(__file__).resolve().parent.parent / "backend" / "esquema.sql"


def _sin_comentarios(sql: str) -> str:
    return re.sub(r"--[^\n]*", "", sql)


class VistasTests(unittest.TestCase):
    def test_toda_vista_usa_security_invoker(self):
        sql = _sin_comentarios(ESQUEMA.read_text(encoding="utf-8")).lower()
        vistas = re.findall(
            r"create\s+(?:or\s+replace\s+)?view\s+([\w.]+)(.*?)\bas\b", sql, re.S)
        self.assertTrue(vistas, "no se encontro ninguna vista: revisar el test")
        for nombre, opciones in vistas:
            with self.subTest(vista=nombre):
                self.assertRegex(opciones, r"security_invoker\s*=\s*(true|on)")


if __name__ == "__main__":
    unittest.main()
