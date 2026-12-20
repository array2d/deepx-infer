use proc_macro2::{TokenStream, TokenTree};
use std::{
    env, fs,
    path::{Path, PathBuf},
};
use syn::{
    Attribute, Ident,
    visit::{self, Visit},
};

struct Downloads {
    file: PathBuf,
    modules: PathBuf,
}

fn tests(attributes: &[Attribute]) -> bool {
    attributes.iter().any(|attribute| {
        attribute.path().is_ident("test")
            || (attribute.path().is_ident("cfg")
                && attribute
                    .parse_args::<Ident>()
                    .is_ok_and(|name| name == "test"))
    })
}

impl Downloads {
    fn inspect(file: PathBuf, modules: PathBuf) {
        let tree = syn::parse_file(&fs::read_to_string(&file).unwrap()).unwrap();
        Self { file, modules }.visit_file(&tree);
    }

    fn check(&self, name: &Ident) {
        let symbol = name.to_string();
        let raw = symbol.starts_with("cudaMemcpy") || symbol.starts_with("cuMemcpy");
        let readback = symbol == "download" || symbol.starts_with("download_");
        if self.file == Path::new("src/storage/cuda_memory.rs")
            && (readback || matches!(symbol.as_str(), "cudaMemcpy" | "cudaMemcpy2D"))
        {
            return;
        }
        if raw || readback || symbol == "DeviceToHost" {
            let location = name.span().start();
            let operation = if raw {
                "unclassified CUDA copy, possible CUDA D2H"
            } else {
                "possible CUDA D2H"
            };
            println!(
                "cargo:warning={}:{}:{} {operation} via {name}",
                self.file.display(),
                location.line,
                location.column + 1
            );
        }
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

impl<'tree> Visit<'tree> for Downloads {
    fn visit_item_mod(&mut self, module: &'tree syn::ItemMod) {
        if tests(&module.attrs) {
            return;
        }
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

    fn visit_item_fn(&mut self, function: &'tree syn::ItemFn) {
        if function.sig.ident == "read_device"
            && self.file == Path::new("src/storage/cuda_memory.rs")
        {
            return;
        }
        if !tests(&function.attrs) {
            visit::visit_item_fn(self, function);
        }
    }

    fn visit_impl_item_fn(&mut self, function: &'tree syn::ImplItemFn) {
        if !tests(&function.attrs) {
            visit::visit_impl_item_fn(self, function);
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

fn main() {
    println!("cargo:rerun-if-changed=src");
    for entry in ["src/lib.rs", "src/main.rs"] {
        Downloads::inspect(entry.into(), "src".into());
    }
    let cuda = PathBuf::from(env::var("CUDA_HOME").unwrap()).join("lib64");
    println!("cargo:rerun-if-env-changed=CUDA_HOME");
    println!("cargo:rustc-link-search=native={}", cuda.display());
    println!(
        "cargo:rustc-link-arg=-Wl,--disable-new-dtags,-rpath,{}",
        cuda.display()
    );
    println!("cargo:rustc-link-lib=dylib=cudart");
    println!("cargo:rerun-if-env-changed=KVSPACE_LIBRARY");
    let directory = PathBuf::from(env::var("KVSPACE_LIBRARY").unwrap())
        .canonicalize()
        .unwrap();
    println!("cargo:rustc-link-search=native={}", directory.display());
    println!("cargo:rustc-link-arg=-Wl,-rpath,{}", directory.display());
    println!("cargo:rustc-link-lib=dylib:+verbatim=libkvspace.so.2");
}
