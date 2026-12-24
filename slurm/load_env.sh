# Source from Bash. Read literal KEY=value lines without executing shell code.
# Nonempty job environment variables take precedence over checkout defaults.
load_project_env() {
    local file="$1/.env" line key value
    [[ -e "$file" ]] || return 0
    if [[ ! -f "$file" || ! -r "$file" || ! -O "$file" || -L "$file" ||
          $(stat -c %a -- "$file") != 600 ]]; then
        echo 'Expected an owner-only project .env file (chmod 600 .env).' >&2
        return 1
    fi
    while IFS= read -r line || [[ -n "$line" ]]; do
        line=${line%$'\r'}
        key=${line%%=*}
        value=${line#*=}
        case "$key" in
            HF_TOKEN|HF_META_TOKEN|HF_HOME|\
            OPENAI_API_KEY|OPENAI_BASE_URL|OPENAI_MODEL|\
            GEMINI_API_KEY|GOOGLE_CLOUD_API_KEY|GEMINI_MODEL|PROJECT_ID|PROJECT_NUMBER|\
            ANTHROPIC_API_KEY|ANTHROPIC_MODEL|OLLAMA_BASE_URL|OLLAMA_MODEL|\
            WORK_DIR|VENV_PATH|NOTIFY_EMAIL) ;;
            ''|'#'*) continue ;;
            *) echo 'Unsupported .env entry. See .env.example.' >&2; return 1 ;;
        esac
        if [[ "$line" != *=* ]]; then
            echo 'Expected KEY=value in .env.' >&2
            return 1
        fi
        case "$value" in
            \"*\") value=${value:1:-1} ;;
            \'*\') value=${value:1:-1} ;;
        esac
        if [[ -z ${!key:-} && -n "$value" ]]; then
            export "$key=$value"
        fi
    done < "$file"
}
set +x
load_project_env "$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
