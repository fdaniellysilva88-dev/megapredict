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
        for pagina in ["Validação temporal","Análise Preditiva — Mega da Virada","Gerador de combinações","Calculadora","Simulação Monte Carlo","Dados e metodologia"]:
            at.sidebar.radio[0].set_value(pagina).run()
            self.assertFalse(at.exception, f"{pagina}: {at.exception}")
            self.assertEqual(at.title[0].value,pagina)
            if pagina=="Análise Preditiva — Mega da Virada":
                self.assertEqual(at.metric[4].value,"Recência geral 75/25")
                self.assertTrue(any("Não foi demonstrada" in i.value for i in at.info))
                self.assertEqual(at.selectbox[0].value,"Recência geral 75/25")
                at.slider[0].set_value(7).run()
                self.assertFalse(at.exception,str(at.exception))
                tabela=next(x.value for x in at.dataframe if "subcombinações" in x.value.columns)
                self.assertTrue((tabela["subcombinações"]==7).all())
                at.selectbox[0].set_value("Uniforme").run()
                self.assertFalse(at.exception,str(at.exception))
                tabela=next(x.value for x in at.dataframe if "subcombinações" in x.value.columns)
                self.assertTrue((tabela["razão hipótese/justa"]==1).all())
                at.slider[0].set_value(20).run()
                self.assertFalse(at.exception,str(at.exception))
                tabela=next(x.value for x in at.dataframe if "subcombinações" in x.value.columns)
                self.assertTrue((tabela["subcombinações"]==38760).all())
            if pagina=="Gerador de combinações":
                at.selectbox[0].set_value("Recentes (50)").run()
                self.assertFalse(at.exception, str(at.exception))
                at.number_input[0].set_value(3).run()
                self.assertFalse(at.exception,str(at.exception))
                self.assertEqual(len(at.dataframe[0].value),3)
                at.slider[0].set_value(7).run()
                self.assertFalse(at.exception, str(at.exception))
                self.assertTrue((at.dataframe[0].value["subcombinações"]==7).all())
                at.slider[0].set_value(20).run()
                self.assertFalse(at.exception,str(at.exception))
                self.assertTrue((at.dataframe[0].value["subcombinações"]==38760).all())
            if pagina=="Calculadora":
                at.multiselect[0].set_value([1,2,3]).run()
                self.assertFalse(at.exception,str(at.exception))
                self.assertTrue(any("exatamente 6" in w.value for w in at.warning))
                at.multiselect[0].set_value([1,2,3,4,5,6]).run()
                self.assertFalse(at.exception,str(at.exception))
                at.slider[0].set_value(7).run()
                self.assertFalse(at.exception,str(at.exception))
                self.assertEqual(len(at.multiselect[0].value),7)
                self.assertEqual(at.metric[0].value,"0,000013982%")
                at.slider[0].set_value(20).run()
                self.assertFalse(at.exception,str(at.exception))
                self.assertEqual(len(at.multiselect[0].value),20)
            if pagina=="Simulação Monte Carlo":
                at.selectbox[0].set_value(1000).run()
                self.assertFalse(at.exception,str(at.exception))
                self.assertEqual(int(at.dataframe[1].value["simulados"].sum()),1000)
                at.slider[0].set_value(12).run()
                self.assertFalse(at.exception,str(at.exception))
                self.assertEqual(len(at.multiselect[0].value),12)
                self.assertEqual(int(at.dataframe[1].value["simulados"].sum()),1000)
                self.assertEqual(len(at.dataframe[2].value),3)

if __name__=="__main__":
    unittest.main()
