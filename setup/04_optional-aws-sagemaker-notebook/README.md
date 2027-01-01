# AWS CloudFormation テンプレート: LLMs-from-scratch リポジトリを使った Jupyter Notebook

この CloudFormation テンプレートは、実行ロール（execution role）と LLMs-from-scratch GitHub リポジトリを含む、GPU 対応の Jupyter Notebook を Amazon SageMaker 上に作成します。

## 作成される内容:

1. SageMaker ノートブックインスタンスに必要な権限を持つ IAM ロールを作成します。
2. ノートブックインスタンスを暗号化するための KMS キーとエイリアスを作成します。
3. 次の処理を行うノートブックインスタンスのライフサイクル設定スクリプトを作成します:
   - ユーザーのホームディレクトリに専用の Miniconda をインストールします。
   - CUDA サポート付きの TensorFlow 2.15.0 と PyTorch 2.1.0 を使うカスタム Python 環境を作成します。
   - Jupyter Lab、Matplotlib などの便利なライブラリを追加でインストールします。
   - カスタム環境を Jupyter カーネルとして登録します。
4. GPU 対応のインスタンスタイプ、実行ロール、デフォルトのコードリポジトリなど、指定された設定で SageMaker ノートブックインスタンスを作成します。

## 使い方:

1. CloudFormation テンプレートファイル（`cloudformation-template.yml`）をダウンロードします。
2. AWS Management Console で CloudFormation サービスに移動します。
3. 新しいスタックを作成し、テンプレートファイルをアップロードします。
4. ノートブックインスタンスの名前を指定します（例: "LLMsFromScratchNotebook"）（デフォルトは LLMs-from-scratch GitHub リポジトリです）。
5. テンプレートのパラメータを確認して承認し、スタックを作成します。
6. スタックの作成が完了すると、SageMaker コンソールで SageMaker ノートブックインスタンスが利用可能になります。
7. ノートブックインスタンスを開き、事前設定済みの環境を使って LLMs-from-scratch のプロジェクトに取り組み始めます。

## 主なポイント:

- テンプレートは、50GB のストレージを持つ GPU 対応（`ml.g4dn.xlarge`）のノートブックインスタンスを作成します。
- CUDA サポート付きの TensorFlow 2.15.0 と PyTorch 2.1.0 を使うカスタム Miniconda 環境をセットアップします。
- カスタム環境は Jupyter カーネルとして登録され、ノートブックで利用できるようになります。
- テンプレートは、ノートブックインスタンスを暗号化するための KMS キーと、必要な権限を持つ IAM ロールも作成します。
