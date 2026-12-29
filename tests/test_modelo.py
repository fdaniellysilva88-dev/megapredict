import unittest
from pathlib import Path
import math
from itertools import combinations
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
    def test_probabilidades_ampliadas(self):
        for k in range(6,21):
            self.assertAlmostEqual(sum(m.prob_acertos(r,k) for r in range(7)),1.)
            self.assertAlmostEqual(m.prob_acertos(6,k),math.comb(k,6)/m.TOTAL)
            self.assertAlmostEqual(m.prob_selecao(range(1,k+1),np.ones(60)),m.prob_acertos(6,k))
        self.assertAlmostEqual(m.prob_acertos(6,7),1/7151980)
        for k in (5,21):
            with self.assertRaises(ValueError):m.prob_acertos(6,k)
        with self.assertRaises(ValueError):m.validar_selecao([1,2,3,4,5,6,6])
        w=m.pesos(self.estado,"Recentes (50)")
        j=tuple(range(1,9))
        self.assertAlmostEqual(m.prob_selecao(j,w),sum(m.prob(c,w) for c in combinations(j,6)))
    def test_geradores_ampliados(self):
        w=m.pesos(self.estado,"Recentes (50)")
        for k in (7,12,20):
            u=m.gerar_uniforme(100,42,k)
            self.assertEqual(len(set(u)),100)
            self.assertTrue(all(len(j)==k for j in u))
            t=m.gerar_top(w,100,k)
            self.assertEqual(len(set(t)),100)
            p=[m.prob_selecao(j,w) for j in t]
            self.assertTrue(all(a>=b-1e-16 for a,b in zip(p,p[1:])))
            self.assertEqual(set(t[0]),set(np.argsort(w)[-k:]+1))
    def test_cobertura_exata_sem_duplicar(self):
        a=(1,2,3,4,5,6,7)
        b=(1,2,3,4,5,6,8)
        c=(55,56,57,58,59,60)
        self.assertEqual(m.cobertura_selecoes([a,b])["unicas"],13)
        self.assertEqual(m.cobertura_selecoes([a,b])["repetidas"],1)
        self.assertEqual(m.cobertura_selecoes([a,a])["unicas"],7)
        self.assertEqual(m.cobertura_selecoes([a,c])["unicas"],8)
        self.assertEqual(m.cobertura_selecoes([tuple(range(1,21))])["unicas"],38760)
        js=m.gerar_uniforme(10,43,12)
        canon={c for j in js for c in combinations(j,6)}
        self.assertEqual(m.cobertura_selecoes(js)["unicas"],len(canon))
    def test_simulacao_comparativa(self):
        j=tuple(range(1,21))
        d=m.simular_comparativo({"a":j,"b":j,"c":tuple(range(21,41))},1000,42)
        pd.testing.assert_frame_equal(d["a"],d["b"])
        for df in d.values():
            self.assertEqual(int(df.simulados.sum()),1000)
            self.assertAlmostEqual(float(df["teórica (%)"].sum()),100.)
            self.assertAlmostEqual(float(df.loc[df.acertos==6,"teórica (%)"].iloc[0]),100*m.prob_acertos(6,20))
    def test_hibrido_pesos_e_marginais(self):
        vazio=m.iniciar_hibrido()
        for modelo in m.HIBRIDOS:
            np.testing.assert_allclose(m.pesos_hibridos(vazio,modelo),np.ones(60))
        h=m.estado_hibrido(self.dados)
        self.assertEqual(h["n_virada"],17)
        self.assertEqual(int(h["virada"].sum()),102)
        self.assertEqual(h["geral"]["n"],3099)
        for modelo in m.HIBRIDOS:
            w=m.pesos_hibridos(h,modelo)
            self.assertTrue(np.all(w>0))
            marg=m.marginais(w)
            self.assertAlmostEqual(float(marg.sum()),6.)
            self.assertTrue(np.all((marg>=0)&(marg<=1)))
            r=m.ranking_hibrido(h,modelo)
            self.assertEqual(len(r),60)
            self.assertAlmostEqual(float(r["hipótese marginal (%)"].sum()),600.)
        np.testing.assert_allclose(m.marginais(np.ones(60)),0.1)
    def test_hibrido_backtest_temporal(self):
        r=m.backtest_hibrido(self.dados)
        self.assertEqual((r["n_val"],r["n_teste"]),(6,5))
        self.assertEqual(r["escolhido"],"Recência geral 75/25")
        self.assertEqual(r["alternativa"],"Recência geral 75/25")
        self.assertAlmostEqual(r["ganho"],-0.26397783620164506,places=8)
        self.assertAlmostEqual(r["e_valor"],math.exp(r["ganho"]*5))
        self.assertFalse(r["evidencia"])
        self.assertEqual(r["teste"].iloc[0].modelo,"Uniforme")
        met=r["metricas"]
        self.assertTrue((met["geral anterior"]==met.concurso-1).all())
        self.assertTrue((met["Viradas anteriores"]==met["edição"]-2009).all())
        self.assertEqual(met["edição"].max(),2025)
        self.assertEqual(set(met[met["partição"]=="Validação"]["edição"]),set(range(2015,2021)))
        mod=self.dados.copy()
        mod.loc[mod.concurso==2955,m.COLS]=[1,2,3,4,5,6]
        r2=m.backtest_hibrido(mod)
        self.assertEqual(r["alternativa"],r2["alternativa"])
        pd.testing.assert_frame_equal(r["val"],r2["val"])
        pd.testing.assert_frame_equal(met[met["edição"]<2025],r2["metricas"][r2["metricas"]["edição"]<2025])
    def test_hibrido_selecoes(self):
        h=m.estado_hibrido(self.dados)
        for modelo in m.HIBRIDOS:
            w=m.pesos_hibridos(h,modelo)
            for k in (6,7,20):
                js=m.selecoes_hibridas(h,modelo,5,2026,k)
                self.assertEqual(len(set(js)),5)
                self.assertTrue(all(len(j)==k for j in js))
                df=m.tabela_hibrida(h,modelo,js)
                np.testing.assert_allclose(df["sorteio justo (%)"],100*m.prob_acertos(6,k))
                self.assertTrue((df["subcombinações"]==math.comb(k,6)).all())
                if modelo=="Uniforme":
                    np.testing.assert_allclose(df["razão hipótese/justa"],1.)
                else:
                    np.testing.assert_allclose(np.sort(w[np.array(js[0])-1]),np.sort(w)[-k:])
                    self.assertTrue(all(a>=b-1e-12 for a,b in zip(df["hipótese de sena (%)"],df["hipótese de sena (%)"][1:])))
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
