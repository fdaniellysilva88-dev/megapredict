import unittest
from pathlib import Path
import math
import numpy as np
import pandas as pd
import modelo as m

class TestModelo(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.raw=(Path(__file__).parents[1]/"data/megasena_1996_2026.csv").read_bytes()
        cls.dados=m.ler_base(cls.raw)
        cls.estado=m.estado_final(cls.dados)

    def test_base(self):
        self.assertEqual(m.identidade(self.raw),m.HASH_ORIGINAL)
        self.assertEqual(len(self.dados),3099)
        self.assertEqual(int(self.dados.virada.sum()),17)
        self.assertEqual(self.dados.groupby("particao").size().to_dict(),{"Treino inicial":1665,"Validação":665,"Teste final":769})
    def test_upload_invalido(self):
        for raw in (b'',b'concurso;data;dezenas\n1;1996-03-11;1 1 2 3 4 5\n',b'concurso;data;dezenas\n2;1996-03-11;1 2 3 4 5 6\n'):
            with self.assertRaises(ValueError): m.ler_base(raw)
    def test_normalizador(self):
        self.assertAlmostEqual(m.normalizador(np.ones(60)),m.TOTAL)
        self.assertAlmostEqual(m.normalizador(np.array([1.,2.,3.,4.]),2),35.)
        self.assertAlmostEqual(m.prob((1,2,3,4,5,6),np.ones(60)),m.P0)
    def test_frequencia(self):
        f=m.frequencia(self.dados)
        self.assertEqual(int(f["ocorrências"].sum()),18594)
        self.assertEqual(int(f.loc[f.dezena==10,"ocorrências"].iloc[0]),365)
    def test_geradores(self):
        jogos=m.gerar_uniforme(20)
        self.assertEqual(len(set(jogos)),20)
        self.assertEqual(jogos,m.gerar_uniforme(20))
        w=m.pesos(self.estado,"Recentes (50)")
        js=m.gerar_top(w,20)
        self.assertEqual(len(set(js)),20)
        ps=[m.prob(j,w) for j in js]
        self.assertTrue(all(a>=b-1e-16 for a,b in zip(ps,ps[1:])))
        self.assertEqual(js[0],(10,14,27,28,30,43))
        with self.assertRaises(ValueError):m.validar_jogo([1,1,2,3,4,5])
    def test_prob_acertos(self):
        self.assertAlmostEqual(sum(m.prob_acertos(i) for i in range(7)),1.)
        self.assertAlmostEqual(m.prob_acertos(6),m.P0)
    def test_simulacao(self):
        s=m.simular([5,10,17,33,36,58],1000)
        self.assertEqual(int(s.simulados.sum()),1000)
        self.assertAlmostEqual(float(s["teórica (%)"].sum()),100.)
    def test_backtest(self):
        r=m.backtest(self.dados)
        self.assertEqual(r["escolhido"],"Uniforme")
        self.assertEqual(r["alternativa"],"Recentes (50)")
        self.assertEqual(len(r["especiais"]),10)
        self.assertAlmostEqual(r["ganho"],-0.009659,places=5)
        self.assertLess(r["ic"][0],0)
        self.assertGreater(r["ic"][1],0)

if __name__=="__main__":
    unittest.main()
