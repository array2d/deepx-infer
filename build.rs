use std::{env, path::PathBuf};

fn main() {
    let cuda = PathBuf::from(env::var("CUDA_HOME").unwrap()).join("lib64");
    println!("cargo:rerun-if-env-changed=CUDA_HOME");
    println!("cargo:rustc-link-search=native={}", cuda.display());
    println!(
        "cargo:rustc-link-arg=-Wl,--disable-new-dtags,-rpath,{}",
        cuda.display()
    );
    println!("cargo:rustc-link-lib=dylib=cudart");
    for (variable, library) in [
        ("KVSPACE_LIBRARY", "dylib:+verbatim=libkvspace.so.2"),
        ("TILELANG_LIBRARY", "dylib=inference"),
    ] {
        println!("cargo:rerun-if-env-changed={variable}");
        let directory = PathBuf::from(env::var(variable).expect(variable))
            .canonicalize()
            .unwrap();
        println!("cargo:rustc-link-search=native={}", directory.display());
        println!("cargo:rustc-link-arg=-Wl,-rpath,{}", directory.display());
        println!("cargo:rustc-link-lib={library}");
    }
}
