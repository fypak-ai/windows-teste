# windows-teste

Repositório público de teste do Fretwik para rodar tarefas Windows no
runner grátis `windows-latest` do GitHub Actions, usando o espaço e a
skill "Windows no GitHub Actions" do Muse.

Workflows (disparo manual, aba Actions ou pelo espaço):

- `.github/workflows/windows-proof.yml` — mostra o desktop Windows com
  informações do sistema e sobe o screenshot `windows-proof.png` como
  artifact. É o teste de prova.
- `.github/workflows/windows-workload.yml` — modelo geral: specs do
  runner, download/extração de ferramenta portátil opcional (input
  `tool_url`), smoke test, screenshot e artifacts.

Nada de dado pessoal ou segredo neste repo: ele é público para os
minutos do runner padrão serem grátis e ilimitados. A máquina do runner
é descartável; o que importa volta como artifact.
