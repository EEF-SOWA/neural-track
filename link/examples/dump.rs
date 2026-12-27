//! Print the live Neural Track Send slots: `cargo run -p neural_track_link --example dump [seconds]`.

use neural_track_link::{now_ms, Link, DEFAULT_NAME};

fn main() {
    let seconds: u64 = std::env::args().nth(1).and_then(|s| s.parse().ok()).unwrap_or(1);
    let link = match Link::open(DEFAULT_NAME) {
        Ok(link) => link,
        Err(e) => {
            eprintln!("cannot open {DEFAULT_NAME}: {e}");
            std::process::exit(1);
        }
    };
    for _ in 0..seconds {
        let now = now_ms();
        let live: Vec<_> = link.table().live(now).collect();
        println!("{} live slot(s)", live.len());
        for r in live {
            let bands: Vec<String> = r.bands.iter().map(|b| format!("{b:.1}")).collect();
            println!(
                "  slot {:>2} role {} lufs {:>6.1} age {:>4} ms bands [{}]",
                r.slot,
                r.role,
                r.lufs,
                r.age_ms,
                bands.join(" ")
            );
        }
        std::thread::sleep(std::time::Duration::from_secs(1));
    }
}
