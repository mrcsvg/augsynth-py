# Especificação — desempenho do ajuste de `AugSynth`

**Data**: 2026-12-20. **Versão analisada**: 0.6.0 (`main` em `d8b165b`).
**Status**: etapa 1 (ridge dual, §6) implementada; as demais seguem como
proposta. Os números e trechos de código abaixo descrevem a versão analisada,
anterior à etapa 1. Os protótipos de medição ficaram fora do repositório e são descartáveis; as fórmulas de que a
implementação precisa estão reproduzidas neste documento.

**Objetivo**: tornar `AugSynth.fit` (e a validação cruzada de λ em particular)
muito mais rápido, sem mudar resultados além de tolerância numérica, sem
dependência nova e sem mudar a API pública.

**Resumo**: duas mudanças internas levam o ajuste com CV de 0,16–3,4 s para
8–50 ms no caso 1 tratado × 500 donors (medido em protótipo). Com as duas
aplicadas por fora do pacote, as 62 provas de paridade com R passam sem
alteração e 220 dos 226 testes unitários passam; os 6 restantes estão
explicados em §5.

---

## 1. Diagnóstico medido

### 1.1 Ambiente e caso de teste

Apple M5 (10 núcleos), Python 3.11.15, numpy 2.4.4 (Accelerate), scipy 1.17.1,
cvxpy 1.8.2, clarabel 0.11.1. Painel sintético: 1 tratado, 500 donors, pré de
12/24/48 meses, pós de 12; modelo de fatores (nível, tendência, sazonalidade,
passeio aleatório) com ruído. Tempos são o mínimo de 3 a 7 repetições; a
máquina estava com outras cargas durante parte das medições, então trate
diferenças abaixo de ~20% como ruído.

### 1.2 Linha de base (v0.6.0)

| Chamada | T0=12 | T0=24 | T0=48 |
|---|---|---|---|
| `Synth().fit` | 12 ms | 17 ms | 25 ms |
| `AugSynth(lambda_=1.0).fit` (sem CV) | 12 ms | 17 ms | 26 ms |
| `AugSynth(lambda_grid=<6 valores>).fit` | 162 ms | 381 ms | 1 239 ms |
| `AugSynth().fit` (grade padrão, 50 valores) | 734 ms | 1 401 ms | 3 366 ms |
| `conformal_pvalue(fit, h0)` (um `h0`) | 11 ms | 16 ms | 19 ms |

A linha da grade de 6 valores reproduz os números do relato original
(0,15 / 0,36 / 1,14 s).

### 1.3 Onde o tempo vai (T0=48, 500 donors)

| Parte | Grade de 6 | Grade de 50 (padrão) |
|---|---|---|
| Total de `fit` (sob `cProfile`) | 1,68 s | 3,86 s |
| `_loo_cv_lambda` | 1,64 s (98%) | 3,83 s (99%) |
| — 49 chamadas a `_solve_simplex_qp` | 1,31 s | 1,32 s |
| — `_ridge_augment` | 289 chamadas, 0,35 s | 2 401 chamadas, 2,53 s |
| `long_to_wide` e o resto | ~0,01 s | ~0,01 s |

### 1.4 O que o diagnóstico inicial acertou e o que precisa de correção

Confirmado:

- A CV domina o ajuste (98–99%).
- Cada chamada a `_solve_simplex_qp` monta um problema `cvxpy` novo
  ([classical.py:287-291](../src/augsynth_py/synth/classical.py#L287)).

Correções:

1. **Os pesos do simplex já são resolvidos uma vez por dobra, não por λ.**
   [augmented.py:465-472](../src/augsynth_py/synth/augmented.py#L465) faz esse
   cache desde a v0.2, e `test_loo_cv_solves_one_qp_per_fold` o protege. A
   hipótese "recalcular ômega só por dobra" já está implementada; são T0 + 1
   QPs por ajuste.
2. **Com a grade padrão, o gargalo maior é o ridge, não o QP.** São
   T0 × 50 = 2 400 chamadas a `numpy.linalg.solve` num sistema 500 × 500
   (~1 ms cada), 2,5 s dos 3,9 s. O relato original usou grade de 6, onde o
   ridge pesa só 0,35 s.
3. **O custo do QP é o próprio Clarabel, não o `cvxpy`.** Chamando o Clarabel
   direto, com os mesmos dados, as 48 dobras caem de 900 ms para 726 ms; com
   problema parametrizado (DPP), para 708 ms. A sobrecarga do `cvxpy` é de
   ~20%, não a metade que o perfil sugeria (o `cProfile` infla o custo de
   código Python com muitas chamadas pequenas). Tirar o `cvxpy` ou usar
   `Parameter` rende no máximo 1,25×.
4. **O `cvxpy` já entrega ao Clarabel a formulação enxuta** (500 pesos + T0
   resíduos, objetivo diagonal). Não há ganho em reformular o problema para o
   mesmo solver.

---

## 2. As duas mudanças que resolvem o problema

### 2.1 Mudança A — ridge em forma dual, uma decomposição por dobra

**Onde**: `_ridge_augment` e o laço de grade de `_loo_cv_lambda`
([augmented.py:89](../src/augsynth_py/synth/augmented.py#L89),
[augmented.py:474-489](../src/augsynth_py/synth/augmented.py#L474)).

**Ideia**. Hoje γ sai de um sistema J × J (J = 500 donors):
γ = (Y₀ᵀY₀ + λI)⁻¹ Y₀ᵀ r, com r = y₁ − Y₀ω. A identidade
(Y₀ᵀY₀ + λI)⁻¹Y₀ᵀ = Y₀ᵀ(Y₀Y₀ᵀ + λI)⁻¹ dá o mesmo γ por um sistema T × T
(T ≤ 48). Para a grade inteira, decompõe-se uma vez por dobra:

- K = Y₀Y₀ᵀ (T0 × T0), calculada uma vez por ajuste. A matriz da dobra t é a
  submatriz de K sem a linha e a coluna t.
- K₍₋ₜ₎ = U diag(s) Uᵀ (`numpy.linalg.eigh`), uma vez por dobra.
- Previsão do período deixado de fora, para todos os λ de uma vez:
  ŷₜ(λ) = y₀ₜ·ωₜ + Σᵢ kᵢ aᵢ / (sᵢ + λ), com a = Uᵀ r₍₋ₜ₎ e k = Uᵀ K₍₋ₜ₎,ₜ.

Quando J < T0 − 1 (painéis como o `GeoLift_PreTest`, 39 donors × 75 períodos),
o lado menor é o primal: decompor Y₀ᵀY₀ (J × J) por dobra. A regra é
decompor sempre o lado de dimensão min(T, J).

**Ganho medido** (parte ridge da CV, grade de 50, T0=48): 2 564 ms → 7 ms. O
ajuste final a λ fixo cai de 1,0 ms para 0,02 ms.

**Efeito nos resultados** (medido, 9 painéis de fatores + 6 de ajuste exato +
3 no formato geo): mesmo λ escolhido em todos; `cv_path` difere em até 7e-9
relativo (mediana 1e-13), no menor λ da grade, onde o sistema primal atual é
mal condicionado; `synthetic_` difere em até 2e-9 absoluto (escala ~30);
pesos em até 3e-10.

**Decisões de desenho**:

- `_ridge_augment` continua sendo o único lugar da fórmula fechada de BFR
  2021 §2.3. A objeção registrada no docstring de `_loo_cv_lambda` ("segunda
  casa para a fórmula num módulo crítico para paridade") se resolve
  extraindo dois auxiliares privados — fatorar (`_ridge_factor`) e resolver
  para um vetor de λ (`_ridge_solve`) — e fazendo `_ridge_augment` e a CV
  chamarem os dois. Atualizar o docstring, que hoje diz que esse cache rendia
  ~10% (era verdade para J = 39; para J = 500 rende 350×).
- λ = 0 mantém o caminho atual (`numpy.linalg.solve` no sistema J × J), para
  não mudar o comportamento desse caso de borda, que com J > T0 é singular.
- Alternativa: SVD fina de Y₀ por dobra em vez de `eigh` do Gram. É mais
  precisa (não eleva o número de condição ao quadrado) e custa 31 ms em vez
  de 6 ms em T0=48. Recomendo o Gram, por ser a mesma álgebra do código
  atual e portanto a mais próxima dos resultados de hoje; a SVD é a opção se
  o mantenedor preferir precisão a proximidade.

### 2.2 Mudança B — NNLS com certificado de unicidade no lugar do Clarabel

**Onde**: `Synth._solve_simplex_qp`
([classical.py:268-312](../src/augsynth_py/synth/classical.py#L268)). Beneficia
`Synth.fit`, `AugSynth.fit`, as T0 dobras da CV e os dois
`conformal_null_residuals` — e, por tabela, `power` e `robustness`.

**Redução exata a NNLS**. Como Σw = 1, y₁ − Y₀w = −(Y₀ − y₁1ᵀ)w. Com
B = Y₀ − y₁1ᵀ (já normalizado pela mesma `scale` de hoje), resolve-se

  u* = argmin_{u ≥ 0} ‖Bu‖² + (1ᵀu − 1)²,  w = u* / (1ᵀu*),

isto é, `scipy.optimize.nnls` sobre a matriz (T+1) × J formada por B com uma
linha de uns, contra o vetor (0, …, 0, 1). Não há parâmetro de penalidade: as
condições KKT de u*, divididas por s = 1ᵀu*, são exatamente as KKT do problema
no simplex com multiplicador ν = (1 − s)/s (e s > 0 sempre, porque o gradiente
em u = 0 é −1). NNLS é o algoritmo de conjunto ativo de Lawson & Hanson
(1974), publicado; a redução acima é derivada aqui, não traduzida de nenhuma
implementação.

**Por que precisa de um certificado**. Com 500 donors e poucos períodos o
mínimo pode não ser único. Quando o tratado cai dentro do fecho convexo dos
donors (ajuste exato no pré), há infinitos vetores de pesos ótimos, e cada
solver devolve um: o Clarabel devolve um ponto interior denso (500 pesos
positivos), o NNLS um vértice esparso. Medido nesse cenário: pesos diferem
em até 0,24 e `synthetic_` no pós em até 1,5 unidade de resultado. Isso não é
tolerância numérica. `docs/methodology.md` §1 já registra essa não-unicidade
em relação ao R.

Por isso o caminho rápido só vale quando a solução é comprovadamente única.
Depois do NNLS, com S = suporte de u*, r = Au* − b:

1. as colunas de A em S têm posto completo;
2. complementaridade estrita: para todo j fora de S,
   cos(Aⱼ, r) = Aⱼᵀr / (‖Aⱼ‖‖r‖) > τ, com ‖r‖ > 1e-9.

As duas juntas garantem mínimo único. Se qualquer uma falhar, ou se o NNLS
esgotar iterações, cai-se no caminho atual (`cvxpy` + Clarabel), que fica no
código como está. Em ajuste exato r = 0 e a condição 2 falha sempre.

**Ganho medido**: QP único 5,7 / 9,0 / 19,7 ms → 0,23 / 0,49 / 0,69 ms
(T0 = 12/24/48); as 48 dobras, 900 ms → 33 ms. No piso de dependências
(scipy 1.12.0 + numpy 1.26.4) o NNLS resolve os mesmos 60 problemas sem
falha e com o mesmo objetivo (diferença 2e-16), só mais lento: mediana
1,7 ms contra 0,5 ms na 1.17.

**Efeito nos resultados** (medido):

- Cenários com solução única (9 de fatores, 3 geo): mesmo λ em todos; pesos
  diferem em até 7e-6 no ajuste final e 5e-5 nas dobras; `synthetic_` em até
  2e-5 absoluto (6e-7 relativo); `att_` em até 5e-6.
- Essa diferença é erro do Clarabel, não do NNLS: o objetivo do NNLS é menor
  ou igual em todos os casos, e o Clarabel com tolerância apertada (1e-10)
  converge para o resultado do NNLS (diferença de 6e-12 a 1e-9 em 9 painéis). `methodology.md` §7.2
  já documenta o piso de ~1e-7 do Clarabel nos pesos.
- Cenários de ajuste exato (6): 100% de fallback, resultado idêntico ao atual
  bit a bit.
- Menor cosseno observado nos casos únicos: 2e-6 (mediana ~1e-3). Usei
  τ = 1e-8 no protótipo. A faixa entre 1e-8 e 1e-6 é onde NNLS e Clarabel
  devem divergir mais; o valor de τ precisa ser confirmado em mais painéis
  antes de congelar (ver §6, decisão 2).

**Risco específico: p-valores conformais são estatísticas de posto.** Uma
mudança de 1e-6 nos resíduos só altera um p-valor se dois resíduos estiverem
empatados nessa precisão. Na suíte de paridade com R nenhum p-valor mudou.
Em dois testes unitários de brinquedo, onde o resíduo sob H0 é exatamente
zero e o desempate hoje é feito pelo ruído do Clarabel, o p-valor mudou
(§5.2).

### 2.3 Resultado das duas juntas (protótipo, medido)

| Chamada | T0 | Atual | Só A | A + B | Fator |
|---|---|---|---|---|---|
| `AugSynth` CV, grade de 6 | 12 | 162 ms | 82 ms | 8,4 ms | 19× |
| | 24 | 381 ms | 239 ms | 18,6 ms | 21× |
| | 48 | 1 239 ms | 939 ms | 50 ms | 25× |
| `AugSynth` CV, grade padrão (50) | 12 | 734 ms | 84 ms | 8,7 ms | 84× |
| | 24 | 1 401 ms | 231 ms | 18 ms | 78× |
| | 48 | 3 366 ms | 941 ms | 50 ms | 67× |
| `AugSynth` λ fixo / `Synth.fit` | 12–48 | 12–26 ms | 11–25 ms | 4,4–5,7 ms | 3–5× |
| `conformal_pvalue`, um `h0` | 12–48 | 11–19 ms | 10–17 ms | 0,7–1,2 ms | 16–21× |

Com A + B, a grade deixa de custar: 6 ou 50 valores dão o mesmo tempo. Dos
50 ms restantes em T0=48, 33 ms são as 49 chamadas ao NNLS, 6 ms o `eigh` e
6 ms o `long_to_wide`.

Se os painéis reais caírem no regime de ajuste exato, só a mudança A atua
(coluna "Só A"): o ganho é de 2× a 9× na grade padrão e de 1,3× a 2× na grade
de 6. Vale verificar isso nos dados antes de contar com o fator cheio: basta
ajustar `Synth` e olhar `rmspe_pre_` — perto de zero indica ajuste exato.

---

## 3. Tabela de melhorias candidatas

Esforço: P = até um dia, M = alguns dias. "Medido" = protótipo neste
repositório; "estimado" = não prototipado.

| # | Mudança | Onde | Ganho | Risco de mudar resultado | Dependências / API | Esforço | Veredito |
|---|---|---|---|---|---|---|---|
| A | Ridge dual + uma decomposição por dobra para toda a grade | `_ridge_augment`, `_loo_cv_lambda` | Medido: parte ridge 2 564 → 7 ms; ajuste padrão 3,6–9× | Muito baixo: ≤ 2e-9 em `synthetic_`, mesmo λ | Nenhuma | P | **Fazer primeiro** |
| B | NNLS com certificado de unicidade; Clarabel como fallback | `Synth._solve_simplex_qp` | Medido: QP 25–30×; ajuste com CV 19–84× junto com A | Baixo com o certificado (≤ 2e-5 abs. em `synthetic_`); alto sem ele (até 1,5) | Nenhuma (`scipy` já é dependência) | M | **Fazer em seguida** |
| C | Conjunto ativo próprio com partida a quente entre dobras | novo solver privado em `classical.py` | Estimado: 2–4× sobre os 33 ms do NNLS (50 → ~25 ms em T0=48) | Baixo (mesmo ótimo, mesma checagem) | Nenhuma | M | Só se B não bastar |
| D | Clarabel direto, sem `cvxpy` | `_solve_simplex_qp` | Medido: 1,25× no QP; resultado igual a 1e-12 | Muito baixo | `clarabel` vira dependência direta (pede aprovação) | P | Não fazer |
| E | Problema parametrizado no `cvxpy` (DPP), compilado uma vez | `_solve_simplex_qp` + cache por formato | Medido: 1,27× no QP; resultado igual a 1e-12 | Muito baixo | Nenhuma; exige cache por (T, J), isto é, estado | P | Só como paliativo do caminho de fallback |
| F | Partida a quente no Clarabel | — | Nenhum: ponto interior não aproveita partida a quente | — | — | — | Descartar |
| G | OSQP direto com partida a quente | `_solve_simplex_qp` | Medido: 146 ms a 10,5 s por QP para a mesma precisão (pior que hoje) | Médio | `osqp` direto | — | Descartar |
| H | Gradiente projetado acelerado / Frank-Wolfe | `_solve_simplex_qp` | Medido (FISTA com reinício): 0,7–3,2 s por QP, 36 mil–166 mil iterações | Médio (precisão de 1e-6 nos pesos) | Nenhuma | — | Descartar |
| I | Recalcular ômega só por dobra, não por λ | `_loo_cv_lambda` | Já implementado desde a v0.2 | — | — | — | Nada a fazer |
| J | Dobras em paralelo (`joblib`) | `_loo_cv_lambda` | Medido no caminho atual: 3–4× com 8 processos; irrelevante depois de B | Nenhum | Novo parâmetro `n_jobs` (API) e paralelismo aninhado com `power`/`robustness` | P | Não fazer |
| K | Limitar threads de BLAS | ambiente | Não conclusivo (medição sob carga); depois de A as matrizes são ≤ 48 × 48 e threads não ajudam | Nenhum | — | — | Não fazer; documentar que o paralelismo fica no chamador |
| L | CV em K dobras como opção explícita | `AugSynth.__init__`, `_loo_cv_lambda` | Medido no caminho atual: 5 dobras = 86 ms contra 1 014 ms; depois de A + B economiza ~30 ms | Alto: muda o λ escolhido; R `augsynth` usa LOO | Parâmetro público novo (pede aprovação) | P | Não fazer agora |
| M | Evitar `long_to_wide` repetido em laços externos | `power`, `robustness` | Estimado: até 6 ms por ajuste, que passa a ser ~10–50% do tempo após A + B | Nenhum | Interno | M | Reavaliar depois de B |

Sobre K e J: `CLAUDE.md` já registra que o paralelismo de `power` é por
tarefa no chamador. Depois de A + B um ajuste custa dezenas de milissegundos
e paralelizar por dentro só atrapalharia o `joblib` de fora.

---

## 4. O que os testes atuais cobrem

- **Unitários** (`tests/unit/`, 226 testes, 9,5 s): 35 em `test_augsynth.py`
  cobrem a forma fechada do ridge num caso minúsculo, decomposição
  ω + γ, limites de λ grande e pequeno, a CV contra cálculo manual,
  contagem de QPs por dobra, mensagens de erro com contexto de dobra e λ, e
  determinismo.
- **Paridade com R** (`tests/validation_against_r/`, 61 testes + 1 lento):
  caminho contrafactual com `atol=1e-4, rtol=1e-4`, pesos com `atol=1e-3`,
  λ escolhido pela CV, curva de p-valores conformais, poder e
  robustez.
- **Não coberto**: nenhum painel com J ≫ T0 (o maior é 39 donors × 75
  períodos); nenhum caso de ajuste exato com muitos donors; nenhum teste de
  desempenho além da contagem de QPs.

---

## 5. Critérios de aceitação

### 5.1 Regressão numérica contra o comportamento atual

O solver atual continua no código como fallback, então a referência não
precisa de arquivos guardados: os testes comparam o caminho novo com o antigo
na mesma execução. Painéis fixos, gerados com semente, cobrindo: 500 donors ×
T0 ∈ {12, 24, 48}; 39 donors × 75 períodos; e ajuste exato (tratado como
combinação convexa de 40 donors) × T0 ∈ {12, 48}.

| Grandeza | Etapa A | Etapa B (casos certificados) | Etapa B (fallback) |
|---|---|---|---|
| `lambda_` | mesmo índice da grade | mesmo índice da grade | idêntico |
| `lambda_cv_path_[:, 1]` | `rtol=1e-7` | `rtol=1e-4` | `rtol=1e-7` |
| `scm_weights_` | idêntico | `atol=1e-4` | idêntico |
| `weights_`, `augmentation_weights_` | `atol=1e-8` | `atol=1e-4` | `atol=1e-8` |
| `synthetic_`, `gap_` | `rtol=1e-8` × escala | `rtol=1e-5` × escala | `rtol=1e-8` × escala |
| `att_` | `rtol=1e-8` × escala | `rtol=1e-5` × escala | `rtol=1e-8` × escala |

"Escala" é max|`actual_`|. Os limites têm folga de 10× a 50× sobre o pior
valor medido (§2.1, §2.2). O critério de "mesmo λ" vale para painéis sem
empate na curva de CV; no cenário de ajuste exato a curva é quase plana
(γ ≈ 0) e o argmin é decidido por arredondamento já hoje, então ali se exige
`synthetic_` igual, não `lambda_` igual.

Critério independente de solver, para a etapa B: em todo caso certificado, o
objetivo ‖y₁ − Y₀w‖² do caminho novo é menor ou igual ao do antigo (folga
relativa 1e-9), w ≥ 0 e Σw = 1 exatos.

### 5.2 Suítes existentes

- `tests/validation_against_r/` passa inteira sem relaxar nenhuma tolerância.
  Medido com o protótipo aplicado por fora: 62 de 62 (incluindo o teste
  marcado `slow`), com 3 941 soluções por NNLS e nenhum fallback.
- `tests/unit/` passa, com estas alterações esperadas (medido: 220 de 226):
  - `test_loo_cv_omega_is_lambda_invariant` compara `cv_path` bit a bit com
    a forma primal; passa a comparar com `rtol=1e-7`.
  - `test_loo_cv_wraps_ridge_failure_with_lambda_and_fold_context` substitui
    `_ridge_augment` para forçar erro; precisa apontar para o novo auxiliar,
    preservando a mensagem com λ e dobra.
  - `test_clear_post_jump_less_plausible_at_zero_than_at_estimate` e
    `test_h0_adjustment_shifts_residuals` (`test_inference_pvalue.py`):
    sob H0 = `att_` o resíduo é exatamente zero e todos os deslocamentos
    empatam; hoje o teste passa porque o ruído do Clarabel desempata. Devem
    ser reescritos com um painel em que o resíduo não seja nulo, como o teste
    vizinho `test_perfect_fit_zero_effect_pvalue_is_one` já faz.
  - `test_parallel_matches_sequential` e
    `test_on_error_raise_propagates_and_record_keeps_going`
    (`test_robustness.py`) falharam só por artefato do protótipo: os
    processos do `joblib` não recebem a substituição feita por fora. Com a
    mudança dentro do pacote devem passar; confirmar.

### 5.3 Testes novos

- Redução NNLS: num caso pequeno com solução única conhecida, confere com a
  solução analítica e com o caminho Clarabel.
- Certificado: um caso de ajuste exato e um com donors duplicados devem cair
  no fallback; um caso genérico não deve. Contar chamadas ao `cvxpy` por
  `monkeypatch`, como `test_loo_cv_solves_one_qp_per_fold` faz hoje.
- Ridge: `_ridge_augment` novo contra a forma primal antiga em T < J, T > J e
  T = J; λ = 0 mantém o comportamento atual.
- Paridade com R num painel largo (J ≫ T0): hoje não existe. Um recorte do
  `GeoLift_PreTest` com 39 donors e pré de 12–20 dias exercita o regime dual
  contra o `augsynth` do R e fecha a lacuna de cobertura.

### 5.4 Desempenho

Sem asserção de tempo de relógio no CI (instável em máquinas compartilhadas).
Em vez disso:

- Testes de contagem: uma decomposição por dobra, independente do tamanho da
  grade; zero chamadas ao `cvxpy` num painel certificado.
- Um script de medição versionado (por exemplo `benchmarks/bench_fit.py`)
  que imprima a tabela de §2.3, rodado à mão antes de cada release, com o
  resultado colado no PR.
- Meta de aceitação, medida nesse script na máquina do mantenedor:
  `AugSynth().fit` com 500 donors × 48 períodos abaixo de 150 ms (hoje
  3,4 s; protótipo 50 ms).

### 5.5 Documentação e regras do projeto

- `docs/methodology.md` §1 e §2: descrever o solver novo, a redução, o
  certificado e o fallback; atualizar a nota de CV.
- Adendo de auditoria clean-room para a redução NNLS e a forma dual
  (derivações deste documento; Lawson & Hanson 1974 para o NNLS).
- `CHANGELOG.md`: entrada em "Changed", avisando que pesos podem mudar na
  ordem de 1e-5 e por quê.
- `mypy --strict` e `ruff` limpos; job `unit-tests-min-deps` verde (o NNLS do
  scipy 1.12 foi verificado só nos 60 problemas de §2.2).

---

## 6. Plano em etapas

Cada etapa é um PR entregável sozinho e pode virar release.

**Etapa 1 — Ridge dual (mudança A).** Extrair `_ridge_factor` /
`_ridge_solve`, reescrever o laço de grade da CV, manter λ = 0 no caminho
atual, ajustar os dois testes de §5.2 e acrescentar os de ridge de §5.3.
Ganho medido: 3,6–9× na grade padrão, 1,3–2× na grade de 6. Risco mínimo.
Esforço: até um dia. Não depende de decisão alguma.

**Etapa 2 — Painel largo na paridade com R.** Só testes: o recorte J ≫ T0 de
§5.3, rodado contra o código da etapa 1. Dá à etapa 3 uma rede de segurança
no regime em que ela mais atua. Esforço: meio dia.

**Etapa 3 — NNLS com certificado (mudança B).** Novo caminho rápido em
`_solve_simplex_qp`, fallback para o Clarabel, testes de §5.1 e §5.3,
reescrita dos dois testes de p-valor, documentação e auditoria. Ganho medido
acumulado: 19–25× na grade de 6, 67–84× na padrão. Esforço: dois a três
dias, a maior parte em testes e documentação. Depende das decisões 1 e 2
abaixo.

**Etapa 4 — Script de medição e nota de release.** `benchmarks/bench_fit.py`,
tabela no PR, entrada no `CHANGELOG`. Esforço: meio dia. Pode ir junto com a
etapa 3.

**Etapa 5 (condicional) — Regime de ajuste exato.** Só se os painéis reais
caírem muito no fallback. Opções, em ordem de preferência: (a) DPP no caminho
de fallback, 1,27× medido, sem dependência; (b) definir um desempate canônico
(por exemplo a solução de norma mínima entre as ótimas), o que permitiria um
solver rápido também ali, mas muda resultados nesse regime e exige decisão do
mantenedor e nova rodada de paridade; (c) conjunto ativo próprio com partida
a quente (item C).

### Decisões que cabem ao mantenedor

1. **Aceitar que os pesos mudem na ordem de 1e-5** em painéis com solução
   única, por troca de um solver de ponto interior por um exato. Não relaxa
   nenhuma tolerância de paridade com R (a suíte passa como está), mas é
   mudança visível para quem compara saídas entre versões.
2. **Valor de τ no certificado.** 1e-8 funcionou em tudo que foi medido.
   Antes de congelar, rodar o protótipo nos painéis reais e ver quantos
   ajustes ficam com cosseno mínimo entre 1e-8 e 1e-6 e quanto NNLS e
   Clarabel diferem neles.
3. **Gram ou SVD na etapa 1** (§2.1). Recomendação: Gram.
4. **Fora do escopo, a menos que peçam**: K dobras (item L), `n_jobs` na CV
   (item J) e `clarabel` como dependência direta (item D). Os três mexem em
   API pública ou dependências e rendem pouco depois das etapas 1 e 3.

---

## 7. O que foi medido e o que é estimativa

Medido em protótipo, neste repositório, no ambiente de §1.1: a linha de base
e o perfil; os ganhos das mudanças A e B, isoladas e juntas; as diferenças
numéricas em 18 painéis sintéticos; a suíte de paridade com R e a unitária
com o protótipo aplicado por fora; o NNLS no piso do scipy; Clarabel direto,
DPP, OSQP, FISTA, dobras em paralelo e K dobras.

Estimado, não prototipado: partida a quente em conjunto ativo próprio (item
C); a economia de evitar `long_to_wide` (item M); os esforços em dias.

Não verificado: o comportamento nos painéis reais de municípios — em
particular quantos caem em ajuste exato; o efeito de threads de BLAS (a
medição ficou contaminada por carga na máquina); versões de scipy entre 1.12 e 1.17 além de 1.14.1.
