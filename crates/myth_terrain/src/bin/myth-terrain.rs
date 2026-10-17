//! Native offline CLI. JSON sample input is an exchange format, not a runtime asset.
use myth_terrain::cook::{
    CookRecipe, PublishFault, SampleInput, cook, fixture_input, import_samples, publish,
    read_dataset, validate_dataset,
};
use myth_terrain::{Error, Result};
use std::{
    env, fs,
    path::{Path, PathBuf},
    process::ExitCode,
};

fn usage() -> &'static str {
    "myth-terrain commands:\n  fixture DIRECTORY [--high-address]\n  import SAMPLES.json SOURCE.myth-terrain\n  cook SOURCE.myth-terrain COOKED.myth-terrain [--max-lod N] [--raw]\n  check ROOT.myth-terrain [--source SOURCE.myth-terrain]\n\nSample JSON: tile_cells, weight_cells, tile_origin:[x,z], tile_count:[x,z],\ncell_size_m:[x,z], height_quantum_m, heights_m:[row-major meter heights].\nOptional coverage:[row-major 0=solid,1=hole,2=outside], layers and layer-major\nweights (u8, sum 255), dataset_id, grid_id, region_lod (default 1).\nHeights size=(tiles_x*N+1)*(tiles_z*N+1); weights use W instead of N.\nUse fixture's samples.json as an editable input example."
}

fn invalid(message: impl Into<String>) -> Error {
    Error::InvalidAsset(message.into())
}
fn read_samples(path: &Path) -> Result<SampleInput> {
    if fs::metadata(path)?.len() > 256 * 1024 * 1024 {
        return Err(Error::BudgetExceeded("sample JSON exceeds 256 MiB".into()));
    }
    Ok(serde_json::from_slice(&fs::read(path)?)?)
}
fn print_json(value: &impl serde::Serialize) -> Result<()> {
    println!("{}", serde_json::to_string_pretty(value)?);
    Ok(())
}

fn execute() -> Result<()> {
    let args: Vec<String> = env::args().skip(1).collect();
    let Some(command) = args.first().map(String::as_str) else {
        println!("{}", usage());
        return Ok(());
    };
    match command {
        "--help" | "-h" | "help" => println!("{}", usage()),
        "fixture" => {
            if !(args.len() == 2 || (args.len() == 3 && args[2] == "--high-address")) {
                return Err(invalid(usage()));
            }
            let directory = PathBuf::from(&args[1]);
            fs::create_dir_all(&directory)?;
            let input = fixture_input(args.len() == 3);
            let input_path = directory.join("samples.json");
            if input_path.exists()
                || directory.join("source.myth-terrain").exists()
                || directory.join("cooked.myth-terrain").exists()
            {
                return Err(invalid(
                    "fixture outputs already exist; select a new directory",
                ));
            }
            fs::write(&input_path, serde_json::to_vec_pretty(&input)?)?;
            let mut source = import_samples(&input)?;
            let source_path = directory.join("source.myth-terrain");
            print_json(&publish(&mut source, &source_path, 3, PublishFault::None)?)?;
            let recipe = CookRecipe::default();
            let recipe_bytes = serde_json::to_vec(&recipe)?;
            let recipe_path = directory.join(format!(
                "recipe-{}.json",
                myth_terrain::sha256_hex(&recipe_bytes)
            ));
            fs::write(recipe_path, recipe_bytes)?;
            let mut cooked = cook(&source, &recipe)?;
            print_json(&publish(
                &mut cooked,
                &directory.join("cooked.myth-terrain"),
                recipe.zstd_level,
                PublishFault::None,
            )?)?;
            print_json(&validate_dataset(&cooked, Some(&source))?)?;
        }
        "import" => {
            if args.len() != 3 {
                return Err(invalid(usage()));
            }
            let input = read_samples(Path::new(&args[1]))?;
            let mut dataset = import_samples(&input)?;
            print_json(&publish(
                &mut dataset,
                Path::new(&args[2]),
                3,
                PublishFault::None,
            )?)?;
            print_json(&validate_dataset(&dataset, None)?)?;
        }
        "cook" => {
            if args.len() < 3 {
                return Err(invalid(usage()));
            }
            let mut recipe = CookRecipe::default();
            let mut i = 3;
            while i < args.len() {
                match args[i].as_str() {
                    "--raw" => recipe.compression = "raw".into(),
                    "--max-lod" => {
                        i += 1;
                        recipe.max_lod = args
                            .get(i)
                            .ok_or_else(|| invalid("missing max LOD"))?
                            .parse()
                            .map_err(|_| invalid("invalid max LOD"))?;
                    }
                    _ => return Err(invalid(usage())),
                }
                i += 1;
            }
            let source_path = Path::new(&args[1]);
            let output = Path::new(&args[2]);
            if source_path == output
                || (output.exists() && fs::canonicalize(source_path)? == fs::canonicalize(output)?)
            {
                return Err(invalid("source and cooked root must be different files"));
            }
            let source = read_dataset(source_path)?;
            let mut cooked = cook(&source, &recipe)?;
            let parent = output
                .parent()
                .filter(|p| !p.as_os_str().is_empty())
                .unwrap_or_else(|| Path::new("."));
            fs::create_dir_all(parent)?;
            let bytes = serde_json::to_vec(&recipe)?;
            let recipe_path =
                parent.join(format!("recipe-{}.json", myth_terrain::sha256_hex(&bytes)));
            if recipe_path.exists() && fs::read(&recipe_path)? != bytes {
                return Err(invalid("existing recipe digest object is corrupt"));
            }
            fs::write(recipe_path, bytes)?;
            print_json(&publish(
                &mut cooked,
                output,
                recipe.zstd_level,
                PublishFault::None,
            )?)?;
            print_json(&validate_dataset(&cooked, Some(&source))?)?;
        }
        "check" => {
            if !(args.len() == 2 || (args.len() == 4 && args[2] == "--source")) {
                return Err(invalid(usage()));
            }
            let dataset = read_dataset(Path::new(&args[1]))?;
            let source = if args.len() == 4 {
                Some(read_dataset(Path::new(&args[3]))?)
            } else {
                None
            };
            print_json(&validate_dataset(&dataset, source.as_ref())?)?;
        }
        _ => return Err(invalid(usage())),
    }
    Ok(())
}

fn main() -> ExitCode {
    match execute() {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("{error}");
            ExitCode::FAILURE
        }
    }
}
