"""Teste das telas com o framework oficial de testes do Streamlit."""
import unittest
from pathlib import Path
from streamlit.testing.v1 import AppTest

class TestInterface(unittest.TestCase):
    def test_todas_as_telas_e_interacoes(self):
        app=Path(__file__).parents[1]/"app.py"
        at=AppTest.from_file(str(app),default_timeout=45).run()
        self.assertFalse(at.exception, str(at.exception))
        self.assertEqual(at.metric[0].value,"3.099")
        at.checkbox[0].check().run()
        self.assertFalse(at.exception, str(at.exception))
        for pagina in ["Validação temporal","Gerador de combinações","Calculadora","Simulação Monte Carlo","Dados e metodologia"]:
            at.sidebar.radio[0].set_value(pagina).run()
            self.assertFalse(at.exception, f"{pagina}: {at.exception}")
            self.assertEqual(at.title[0].value,pagina)
            if pagina=="Gerador de combinações":
                at.selectbox[0].set_value("Recentes (50)").run()
                self.assertFalse(at.exception, str(at.exception))
                at.number_input[0].set_value(3).run()
                self.assertFalse(at.exception,str(at.exception))
                self.assertEqual(len(at.dataframe[0].value),3)
            if pagina=="Calculadora":
                at.multiselect[0].set_value([1,2,3]).run()
                self.assertFalse(at.exception,str(at.exception))
                self.assertTrue(any("exatamente seis" in w.value for w in at.warning))
                at.multiselect[0].set_value([1,2,3,4,5,6]).run()
                self.assertFalse(at.exception,str(at.exception))
            if pagina=="Simulação Monte Carlo":
                at.selectbox[0].set_value(1000).run()
                self.assertFalse(at.exception,str(at.exception))
                self.assertEqual(int(at.dataframe[0].value["simulados"].sum()),1000)

if __name__=="__main__":
    unittest.main()
