use proc_macro2::{TokenStream, TokenTree};
use std::{env, fs, path::PathBuf, process::Command};
use syn::{
    Ident,
    visit::{self, Visit},
};

struct Transfers {
    file: PathBuf,
    modules: PathBuf,
}

impl Transfers {
    fn inspect(file: PathBuf, modules: PathBuf) {
        let tree = syn::parse_file(&fs::read_to_string(&file).unwrap()).unwrap();
        Self { file, modules }.visit_file(&tree);
    }

    fn check(&self, name: &Ident) {
        let symbol = name.to_string();
        let operation = if symbol.starts_with("cudaMemcpy")
            || symbol.starts_with("cuMemcpy")
            || ((symbol.starts_with("cudaGraph") || symbol.starts_with("cuGraph"))
                && symbol.contains("Memcpy"))
        {
            "CUDA memcpy"
        } else if symbol == "download"
            || symbol.starts_with("download_")
            || matches!(symbol.as_str(), "read_device" | "DeviceToHost" | "d2h")
        {
            "possible CUDA D2H"
        } else if matches!(
            symbol.as_str(),
            "memcpy"
                | "__builtin_memcpy"
                | "__builtin_memmove"
                | "memmove"
                | "copy"
                | "copy_from"
                | "copy_to"
                | "copy_nonoverlapping"
                | "copy_from_slice"
                | "copy_within"
                | "copy_to_nonoverlapping"
                | "copy_from_nonoverlapping"
        ) {
            "memory copy"
        } else {
            return;
        };
        let location = name.span().start();
        println!(
            "cargo:warning={}:{}:{} {operation} via {name}",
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

impl<'tree> Visit<'tree> for Transfers {
    fn visit_item_mod(&mut self, module: &'tree syn::ItemMod) {
        let modules = self.modules.join(module.ident.to_string());
        if let Some((_, items)) = &module.content {
            let mut nested = Self {
                file: self.file.clone(),
                modules,
            };
            for item in items {
                nested.visit_item(item);
            }
        } else {
            let file = modules.with_extension("rs");
            Self::inspect(
                if file.is_file() {
                    file
                } else {
                    modules.join("mod.rs")
                },
                modules,
            );
        }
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
    println!("cargo:rerun-if-changed=rwkernel/sm80/packed_mla.cuh");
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
    println!("cargo:rerun-if-changed=src");
    for entry in ["src/lib.rs", "src/main.rs"] {
        Transfers::inspect(entry.into(), "src".into());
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
