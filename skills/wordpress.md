# WordPress & PHP Quick Facts
- Always distinguish a missing array key (`array_key_exists($k, $arr)`) from an explicit `null` (`isset($arr[$k])` returns `false` for both).
- Escape output (`esc_html`, `esc_attr`, `esc_url`, `wp_kses_post`) and sanitize/validate input (`sanitize_text_field`, `absint`, `wp_unslash`).
- Check capabilities (`current_user_can`) and nonces (`check_admin_referer` / `wp_verify_nonce`) before state changes.
- Use `$wpdb->prepare()` for parameterized SQL; never concatenate user input into queries.
- Prefer WordPress coding standards and minimal hooks over modifying core or unrelated plugins.
