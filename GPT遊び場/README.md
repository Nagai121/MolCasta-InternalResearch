# GPT遊び場

MolCasta Internal Research の独立した検証・再実験用領域です。Muse の既存研究ログや学習本体とは区別し、実験の入力、実行コード、評価結果、取得元、再実行方法をセットで保管します。

## 実験一覧
- [ATLAS実軌道・MiniTopol変換・水素結合モデル比較（2026-11-19）](./ATLAS-実軌道-2026-11-19/README.md)

再学習は [ATLAS保存済みAの再評価ワークフロー](https://github.com/Nagai121/MolCasta-InternalResearch/actions/workflows/gpt_playground_atlas_replay.yml) から実行できます。元のATLAS ZIP再取得・MiniTopol再変換は行いません。

## データ保管
Gitのソースツリーにはコードとテキストの測定結果を保持し、大容量の実軌道・変換済みA表現は、この**同じリポジトリのGitHub Release添付ファイル**に保存します。GitHub Actionsの14日間限定アーティファクトは恒久データの代用にしません。

ATLAS公開軌道の利用条件は CC BY-NC 4.0 です。元のZIP、検証に使ったチェックサム、MiniTopol変換結果を区別します。原本と結果はAI生成の合成軌道ではありません。

この場所は実験・比較のための保管場所であり、ここで得た方式をMolCastaの正式仕様に自動採用するものではありません。
