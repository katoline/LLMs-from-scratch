# Docker 環境のセットアップガイド

プロジェクトの依存関係や設定を分離した開発環境を好む場合は、Docker を使う方法が非常に効果的です。この方法ならソフトウェアパッケージやライブラリを手動でインストールする必要がなくなり、一貫した開発環境を確保できます。

このガイドでは、[../01_optional-python-setup-preferences](../01_optional-python-setup-preferences) と [../02_installing-python-libraries](../02_installing-python-libraries) で説明している conda の方法より Docker を好む場合に向けて、本書用のオプションの Docker 環境をセットアップする手順を説明します。

<br>

## Docker のダウンロードとインストール

Docker を使い始める最も簡単な方法は、該当するプラットフォーム向けの [Docker Desktop](https://docs.docker.com/desktop/) をインストールすることです。

Linux（Ubuntu）ユーザーは、代わりに [Docker Engine](https://docs.docker.com/engine/install/ubuntu/) をインストールし、[インストール後の手順](https://docs.docker.com/engine/install/linux-postinstall/) に従うことを好むかもしれません。

<br>

## Visual Studio Code で Docker DevContainer を使う

Docker DevContainer（開発用コンテナ、Development Container）は、開発者が Docker コンテナを本格的な開発環境として使えるようにするツールです。この方法なら、ローカルマシンの構成に関係なく、一貫した開発環境ですぐに作業を始められます。

DevContainer は他の IDE でも動作しますが、DevContainer と組み合わせてよく使われる IDE／エディタは Visual Studio Code（VS Code）です。以下のガイドでは本書の DevContainer を VS Code 上で使う方法を説明しますが、PyCharm でも同様の手順が適用できるはずです。まだインストールしておらず使いたい場合は [インストール](https://code.visualstudio.com/download) してください。

1. この GitHub リポジトリをクローンし、プロジェクトのルートディレクトリに `cd` します。

```bash
git clone https://github.com/rasbt/LLMs-from-scratch.git
cd LLMs-from-scratch
```

2. `setup/03_optional-docker-environment/` の `.devcontainer` フォルダを現在のディレクトリ（プロジェクトのルート）に移動します。

```bash
mv setup/03_optional-docker-environment/.devcontainer ./
```

3. Docker Desktop で、**_desktop-linux_ ビルダー**が起動していて、Docker コンテナのビルドに使われることを確認します（_Docker Desktop_ -> _Change settings_ -> _Builders_ -> _desktop-linux_ -> _..._ -> _Use_ を参照）。

4. [CUDA 対応 GPU](https://developer.nvidia.com/cuda-gpus) をお持ちの場合は、トレーニングと推論（inference）を高速化できます:

    4.1 [こちら](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html#installing-with-apt) の説明に従って **NVIDIA Container Toolkit** をインストールします。NVIDIA Container Toolkit は[こちら](https://docs.nvidia.com/cuda/wsl-user-guide/index.html#nvidia-compute-software-support-on-wsl-2)に記載のとおりサポートされています。

    4.2 Docker Engine デーモンの設定に _nvidia_ をランタイムとして追加します（_Docker Desktop_ -> _Change settings_ -> _Docker Engine_ を参照）。設定に次の行を追加します:

    ```json
    "runtimes": {
        "nvidia": {
        "path": "nvidia-container-runtime",
        "runtimeArgs": []
    ```

    例えば、Docker Engine デーモンの設定 json 全体は次のようになります:

    ```json
    {
      "builder": {
        "gc": {
          "defaultKeepStorage": "20GB",
          "enabled": true
        }
      },
      "experimental": false,
      "runtimes": {
        "nvidia": {
          "path": "nvidia-container-runtime",
          "runtimeArgs": []
        }
      }
    }
    ```

    そして Docker Desktop を再起動します。

5. ターミナルで `code .` と入力して、VS Code でプロジェクトを開きます。または、VS Code を起動し、UI から開くプロジェクトを選択することもできます。

6. 左側の VS Code の _Extensions_ メニューから **Remote Development** 拡張機能をインストールします。

7. DevContainer を開きます。

`.devcontainer` フォルダは `LLMs-from-scratch` のメインディレクトリにあるため（OS の設定によっては `.` で始まるフォルダが表示されないことがあります）、VS Code が自動的に検出し、DevContainer でプロジェクトを開くかどうかを尋ねてくるはずです。検出されない場合は、`Ctrl + Shift + P` を押してコマンドパレットを開き、`dev containers` と入力し始めると、DevContainer 固有のすべてのオプションの一覧が表示されます。


&nbsp;
> ⚠️ **root として実行する場合の注意**
>
> デフォルトでは、DevContainer は *root ユーザー* として実行されます。これはセキュリティ上の理由から一般的には推奨されませんが、本書のセットアップでは簡便さを優先し、必要なすべてのパッケージがコンテナ内にきれいにインストールされるように root 設定を使っています。
>
> コンテナ内で手動で Jupyter Lab を起動しようとすると、次のエラーが表示されることがあります:
>
>   ```bash
>   Running as root is not recommended. Use --allow-root to bypass.
>   ```
>
>   その場合は、次のように実行できます:
>
>   ```bash
>   uv run jupyter lab --allow-root
>   ```
>
> - VS Code で Jupyter 拡張機能を使う場合、通常は手動で Jupyter Lab を起動する必要はありません。拡張機能からノートブックを開けばそのまま動作するはずです。
> - より厳格なセキュリティを好む上級ユーザーは、`.devcontainer.json` を変更して非 root ユーザーを設定できますが、追加の設定が必要で、ほとんどの用途では不要です。



8. **Reopen in Container** を選択します。

これで Docker は、`.devcontainer` の設定で指定された Docker イメージを、まだビルドしていなければビルドし、レジストリから利用可能であればイメージをプルする処理を開始します。

全体の処理は自動で行われ、システムとインターネット速度に応じて数分かかることがあります。必要に応じて VS Code の右下にある "Starting Dev Container (show log)" をクリックすると、現在のビルドの進捗を確認できます。

完了すると、VS Code が自動的にコンテナに接続し、新しく作成された Docker 開発環境内でプロジェクトを再表示します。ローカルマシンで実行している場合と同じようにコードを書き、実行し、デバッグできますが、Docker の分離と一貫性という利点もあります。

&nbsp;
> **警告:**
> ビルド処理中にエラーが発生する場合は、お使いのマシンに互換性のある GPU がないため NVIDIA container toolkit がサポートされていないことが原因の可能性が高いです。その場合は、`devcontainer.json` ファイルを編集して `"runArgs": ["--runtime=nvidia", "--gpus=all"],` の行を削除し、"Reopen Dev Container" の手順を再度実行してください。

9. 完了です。

イメージがプルされてビルドされたら、プロジェクトがコンテナ内にマウントされ、すべてのパッケージがインストールされた状態になっているはずなので、すぐに開発を始められます。

<br>

## Docker イメージのアンインストール

今後使う予定がない場合に Docker のコンテナとイメージをアンインストールまたは削除する手順を以下に示します。この処理はシステムから Docker 自体を削除するものではなく、プロジェクト固有の Docker の成果物を整理するものです。

1. すべての Docker イメージを一覧表示し、DevContainer に関連するイメージを見つけます:

```bash
docker image ls
```

2. イメージ ID または名前を指定して Docker イメージを削除します:

```bash
docker image rm [IMAGE_ID_OR_NAME]
```

<br>

## Docker のアンインストール

Docker は自分には合わないと思い、アンインストールしたい場合は、お使いのオペレーティングシステム向けの手順を説明した公式ドキュメント[こちら](https://docs.docker.com/desktop/uninstall/)を参照してください。
