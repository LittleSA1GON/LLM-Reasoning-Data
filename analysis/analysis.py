from pathlib import Path
import importlib.util
import pandas as pd
import matplotlib.pyplot as plt


def load_run_pipeline(file_path: Path):
    spec = importlib.util.spec_from_file_location(file_path.stem, file_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load module from {file_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if not hasattr(module, 'run_pipeline'):
        raise AttributeError(f"{file_path.name} does not define run_pipeline()")
    return module.run_pipeline


def make_performance_plot(df: pd.DataFrame, name_col: str, out_dir: Path):
    plot_df = df.set_index(name_col)[['accuracy', 'precision_macro', 'recall_macro', 'f1_macro']]
    ax = plot_df.plot(kind='bar', figsize=(10, 6))
    ax.set_title('Model Performance Comparison')
    ax.set_ylabel('Score')
    ax.set_xlabel('Pipeline')
    ax.set_ylim(0, 1.05)
    plt.xticks(rotation=15, ha='right')
    plt.tight_layout()
    plt.savefig(out_dir / 'performance_comparison.png', dpi=200)
    plt.close()


def make_speed_plot(df: pd.DataFrame, name_col: str, out_dir: Path):
    plot_df = df.set_index(name_col)[['train_time_sec', 'inference_time_sec']]
    ax = plot_df.plot(kind='bar', figsize=(10, 6))
    ax.set_title('Training vs Inference Time')
    ax.set_ylabel('Seconds')
    ax.set_xlabel('Pipeline')
    plt.xticks(rotation=15, ha='right')
    plt.tight_layout()
    plt.savefig(out_dir / 'speed_comparison.png', dpi=200)
    plt.close()


def make_scatter_plot(df: pd.DataFrame, name_col: str, out_dir: Path):
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.scatter(df['total_time_sec'], df['f1_macro'])
    for _, row in df.iterrows():
        ax.annotate(row[name_col], (row['total_time_sec'], row['f1_macro']), xytext=(5, 5), textcoords='offset points')
    ax.set_title('F1 Score vs Total Runtime')
    ax.set_xlabel('Total Time (seconds)')
    ax.set_ylabel('Macro F1')
    plt.tight_layout()
    plt.savefig(out_dir / 'performance_vs_speed.png', dpi=200)
    plt.close()


def main():
    project_root = Path(__file__).resolve().parents[1]
    pipelines_dir = project_root / 'pipelines'
    output_dir = project_root / 'analysis' / 'output'
    output_dir.mkdir(parents=True, exist_ok=True)

    pipeline_files = [
        pipelines_dir / 'pipe1TFIDF+MNB.py',
        pipelines_dir / 'pipe2TFIDF+LSVM.py',
        pipelines_dir / 'pipe3WE+NN.py',
        pipelines_dir / 'pipe4TFIDF+KNN.py',
        pipelines_dir / 'pipe5TFIDF+RF.py',
    ]

    results = []
    for pipeline_file in pipeline_files:
        if not pipeline_file.exists():
            raise FileNotFoundError(f"Missing pipeline file: {pipeline_file}")

        print(f"\nRunning: {pipeline_file.name}")
        run_pipeline = load_run_pipeline(pipeline_file)
        result = run_pipeline(project_root / 'data' / 'train_with_task_type.csv')
        results.append(result)

    df = pd.DataFrame(results)

    required_cols = [
        'accuracy',
        'precision_macro',
        'recall_macro',
        'f1_macro',
        'train_time_sec',
        'inference_time_sec',
    ]
    missing = [col for col in required_cols if col not in df.columns]
    if missing:
        raise KeyError(f"Missing expected result columns: {missing}. Found columns: {df.columns.tolist()}")

    name_col = None
    for candidate in ['pipeline', 'pipeline_name', 'name', 'model_name']:
        if candidate in df.columns:
            name_col = candidate
            break
    if name_col is None:
        df.insert(0, 'pipeline', [p.stem for p in pipeline_files])
        name_col = 'pipeline'

    if 'test_size' in df.columns:
        df['inference_ms_per_sample'] = (df['inference_time_sec'] / df['test_size']) * 1000

    df['total_time_sec'] = df['train_time_sec'] + df['inference_time_sec']
    df = df.sort_values(by=['f1_macro', 'accuracy', 'total_time_sec'], ascending=[False, False, True]).reset_index(drop=True)

    print("\n=== COMPARISON RESULTS ===")
    print(df[[name_col, 'accuracy', 'precision_macro', 'recall_macro', 'f1_macro', 'train_time_sec', 'inference_time_sec', 'total_time_sec']].to_string(index=False))

    csv_path = output_dir / 'metrics_summary.csv'
    df.to_csv(csv_path, index=False)
    print(f"\nSaved metrics to: {csv_path}")

    make_performance_plot(df, name_col, output_dir)
    make_speed_plot(df, name_col, output_dir)
    make_scatter_plot(df, name_col, output_dir)
    print(f"Saved figures to: {output_dir}")

    best = df.iloc[0]
    print("\n=== RECOMMENDATION ===")
    print(
        f"Recommended model: {best[name_col]} "
        f"(Accuracy={best['accuracy']:.4f}, F1={best['f1_macro']:.4f}, TotalTime={best['total_time_sec']:.4f}s)"
    )


if __name__ == '__main__':
    main()
