use proc_macro2::{Span, TokenStream, TokenTree};
use std::{env, fs, path::PathBuf, process::Command};
use syn::{
    Expr, Ident,
    spanned::Spanned,
    visit::{self, Visit},
};

struct Transfers {
    file: PathBuf,
}

impl Transfers {
    fn inspect(file: PathBuf) {
        if file.is_dir() {
            let mut entries: Vec<_> = fs::read_dir(file)
                .unwrap()
                .map(|entry| entry.unwrap().path())
                .collect();
            entries.sort();
            for path in entries {
                if !path.is_symlink() {
                    Self::inspect(path);
                }
            }
            return;
        }
        if file.extension().is_none_or(|extension| extension != "rs") {
            return;
        }
        let tree = syn::parse_file(&fs::read_to_string(&file).unwrap()).unwrap();
        Self { file }.visit_file(&tree);
    }

    fn check(&self, name: &Ident) {
        let symbol = name.to_string();
        let operation = if symbol.starts_with("cudaMemcpy")
            || symbol.starts_with("cuMemcpy")
            || ((symbol.starts_with("cudaGraph") || symbol.starts_with("cuGraph"))
                && symbol.contains("Memcpy"))
        {
            "CUDA memcpy"
        } else if symbol == "upload"
            || symbol.starts_with("upload_")
            || matches!(symbol.as_str(), "write_device" | "HostToDevice" | "h2d")
        {
            "possible CUDA H2D"
        } else if matches!(symbol.as_str(), "copy_device" | "copy_shard")
            || symbol.starts_with("distribute_")
            || symbol.starts_with("append_stage_")
            || symbol.contains("replicated_") && !symbol.starts_with("is_")
            || matches!(
                symbol.as_str(),
                "DeviceToDevice"
                    | "d2d"
                    | "append_packed_gather"
                    | "append_attention_gather"
                    | "append_latent"
                    | "route_experts"
                    | "append_router_scatter"
                    | "append_sharded_dispatch"
                    | "append_cache_keys"
                    | "ncclSend"
                    | "ncclRecv"
                    | "ncclBroadcast"
                    | "ncclAllGather"
            )
        {
            "possible device transfer"
        } else if symbol == "download"
            || symbol.starts_with("download_")
            || matches!(symbol.as_str(), "read_device" | "DeviceToHost" | "d2h")
        {
            "possible CUDA D2H"
        } else if symbol.starts_with("copy_")
            || matches!(
                symbol.as_str(),
                "memcpy"
                    | "__builtin_memcpy"
                    | "__builtin_memmove"
                    | "memmove"
                    | "copy"
                    | "bcopy"
                    | "clone_from_slice"
                    | "extend_from_slice"
                    | "extend_from_within"
                    | "write_all"
                    | "read_exact"
            )
        {
            "memory copy"
        } else if matches!(
            symbol.as_str(),
            "clone"
                | "clone_from"
                | "cloned"
                | "copied"
                | "to_vec"
                | "into_owned"
                | "to_owned"
                | "to_vec_in"
                | "extend"
                | "collect"
                | "concat"
                | "repeat"
                | "from_slice"
                | "from_iter"
                | "to_bytes"
                | "to_string"
        ) {
            "possible materialization"
        } else {
            return;
        };
        self.warn(name.span(), operation, &symbol);
    }

    fn warn(&self, span: Span, operation: &str, name: &str) {
        let location = span.start();
        println!(
            "cargo:warning={}:{}:{} [copy] {operation} via {name}",
            self.file.display(),
            location.line,
            location.column + 1
        );
    }

    fn tokens(&self, tokens: TokenStream) {
        for token in tokens {
            match token {
                TokenTree::Group(group) => self.tokens(group.stream()),
                TokenTree::Ident(name) => self.check(&name),
                _ => (),
            }
        }
    }
}

fn memory_access(expr: &Expr) -> bool {
    match expr {
        Expr::Index(_) => true,
        Expr::Unary(unary) => matches!(unary.op, syn::UnOp::Deref(_)),
        Expr::Cast(cast) => memory_access(&cast.expr),
        Expr::Paren(paren) => memory_access(&paren.expr),
        Expr::Field(field) => memory_access(&field.base),
        _ => false,
    }
}

impl<'tree> Visit<'tree> for Transfers {
    fn visit_expr_assign(&mut self, assign: &'tree syn::ExprAssign) {
        if memory_access(&assign.left) && memory_access(&assign.right) {
            self.warn(assign.span(), "possible element copy", "assignment");
        }
        visit::visit_expr_assign(self, assign);
    }

    fn visit_expr_method_call(&mut self, expression: &'tree syn::ExprMethodCall) {
        self.check(&expression.method);
        visit::visit_expr_method_call(self, expression);
    }

    fn visit_expr_path(&mut self, expression: &'tree syn::ExprPath) {
        self.check(&expression.path.segments.last().unwrap().ident);
        visit::visit_expr_path(self, expression);
    }

    fn visit_use_rename(&mut self, rename: &'tree syn::UseRename) {
        self.check(&rename.ident);
    }

    fn visit_macro(&mut self, invocation: &'tree syn::Macro) {
        self.tokens(invocation.tokens.clone());
    }
}

fn build_prefill() {
    let cuda = PathBuf::from(env::var_os("CUDA_HOME").unwrap());
    let blas = env::var_os("CUBLAS_HOME")
        .map(PathBuf::from)
        .unwrap_or_else(|| cuda.clone());
    let out = PathBuf::from(env::var_os("OUT_DIR").unwrap());
    let lib = if blas.join("lib64").exists() {
        blas.join("lib64")
    } else {
        blas.join("lib")
    };
    let kernel = "rwkernel/sm80/prefill.cu";
    println!("cargo:rerun-if-changed={kernel}");
    println!("cargo:rerun-if-changed=rwkernel/sm80/residual.cuh");
    println!("cargo:rerun-if-changed=rwkernel/sm80/packed_mla.cuh");
    println!("cargo:rerun-if-changed=rwkernel/sm80/sharded_dispatch.cuh");
    println!("cargo:rerun-if-env-changed=CUBLAS_HOME");
    assert!(
        Command::new(cuda.join("bin/nvcc"))
            .args([
                "-O3",
                "-std=c++17",
                "-Xcompiler",
                "-fPIC",
                "-arch=sm_80",
                "-I"
            ])
            .arg(blas.join("include"))
            .args(["--lib", kernel, "-o"])
            .arg(out.join("libprefill.a"))
            .status()
            .unwrap()
            .success()
    );
    println!("cargo:rustc-link-search=native={}", out.display());
    println!("cargo:rustc-link-lib=static=prefill");
    println!("cargo:rustc-link-search=native={}", lib.display());
    println!("cargo:rustc-link-arg=-Wl,-rpath,{}", lib.display());
    println!("cargo:rustc-link-lib=dylib:+verbatim=libcublas.so.12");
    println!("cargo:rustc-link-lib=dylib=stdc++");
}

fn main() {
    if env::var_os("CARGO_FEATURE_PREFILL_CUBLAS").is_some() {
        build_prefill();
    }
    let layout = "rwkernel/common/layout.py";
    println!("cargo:rerun-if-changed={layout}");
    let output = PathBuf::from(env::var_os("OUT_DIR").unwrap()).join("indexed_layout.rs");
    assert!(
        Command::new("python3")
            .arg(layout)
            .stdout(fs::File::create(output).unwrap())
            .status()
            .unwrap()
            .success()
    );
    println!("cargo:rerun-if-changed=rwkernel");
    assert!(
        Command::new("python3")
            .args(["rwkernel/copy_audit.py", "--cargo"])
            .status()
            .expect("run GPU copy diagnostics")
            .success(),
        "GPU copy diagnostics failed"
    );
    // Include disabled features, integration tests and files reached via
    // include! or #[path], independently of the current module graph.
    for entry in ["src", "tests", "benches", "examples", "build.rs"] {
        let path = PathBuf::from(entry);
        if path.exists() {
            println!("cargo:rerun-if-changed={entry}");
            Transfers::inspect(path);
        }
    }
    let cuda = PathBuf::from(env::var("CUDA_HOME").unwrap()).join("lib64");
    println!("cargo:rerun-if-env-changed=CUDA_HOME");
    println!("cargo:rustc-link-search=native={}", cuda.display());
    println!(
        "cargo:rustc-link-arg=-Wl,--disable-new-dtags,-rpath,{}",
        cuda.display()
    );
    println!("cargo:rustc-link-lib=dylib=cudart");
    println!("cargo:rerun-if-env-changed=HEAP_LIBRARY");
    let heap = PathBuf::from(env::var("HEAP_LIBRARY").unwrap())
        .canonicalize()
        .unwrap();
    println!(
        "cargo:rerun-if-changed={}/libdeepx_heap_cuda.a",
        heap.display()
    );
    println!("cargo:rustc-link-search=native={}", heap.display());
    println!("cargo:rustc-link-lib=static=deepx_heap_cuda");
    println!("cargo:rustc-link-lib=dylib:+verbatim=libcuda.so.1");
    println!("cargo:rerun-if-env-changed=KVSPACE_LIBRARY");
    let directory = PathBuf::from(env::var("KVSPACE_LIBRARY").unwrap())
        .canonicalize()
        .unwrap();
    println!("cargo:rustc-link-search=native={}", directory.display());
    println!("cargo:rustc-link-arg=-Wl,-rpath,{}", directory.display());
    println!("cargo:rustc-link-lib=dylib:+verbatim=libkvspace.so.4");
}
