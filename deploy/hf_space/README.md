---
title: Agente de Atendimento · Case técnico
emoji: 🛒
colorFrom: blue
colorTo: indigo
sdk: gradio
sdk_version: 6.17.3
python_version: "3.12"
app_file: space_app.py
pinned: false
---

Demo web de um agente de atendimento para e-commerce (pedidos, cancelamentos, sugestões de produtos e dúvidas
sobre a loja), com backend mock. Demo de usuário único: iniciar uma nova conversa reinicia os dados mock.

Na primeira inicialização, o Space baixa o modelo Sentence-BERT (~1 GB) e o dataset, por isso demora alguns minutos.
