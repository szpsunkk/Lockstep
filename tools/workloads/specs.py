"""Workload reconstruction from separately obtained source files."""

from tools.workloads.io import ROOT

POOLS = {
    "int": [7, 13, 19, 23, 31, 47],
    "float": [0.1, 0.25, 0.5, 0.75, 1.5, 2.5],
    "string": ["cedar", "maple", "birch", "amber", "teal", "coral"],
    "letter": ["m", "n", "r", "t", "v", "z"],
    "separator": [":", "|", "-", "_"],
    "radix": [8, 10, 32],
    "region": ["cn_zh"],
    "sample_count": [1, 2, 4, 5, 6],
    "band_threshold": [0, 1, 2, 3, 4],
}


def source_root(project):
    return ROOT / "sources/projects" / project.replace("/", "__") / "code"


def specifications():
    rows = []

    def add(
        project,
        file,
        unit,
        line_contains,
        value,
        q0,
        calls,
        targets,
        pool="string",
        edit_type="constant_config",
        occurrence=0,
    ):
        rows.append(
            dict(
                project=project,
                file=file,
                unit=unit,
                line_contains=line_contains,
                value=value,
                q0=q0,
                calls=calls,
                targets=targets,
                pool=pool,
                edit_type=edit_type,
                occurrence=occurrence,
                edit_origin="synthetic",
            )
        )

    project = "google/langextract"
    file = "langextract/core/debug_utils.py"
    keys = ["api_key", "apikey", "token", "secret", "password", "authorization", "bearer", "jwt"]
    for index, key in enumerate(keys):
        add(
            project,
            file,
            "_REDACT_KEYS",
            '"' + key + '"',
            key,
            "Reading the _REDACT_KEYS set literal in source order, what is string item %d (1-based)?"
            % (index + 1),
            ["_redact_value(%r, 'kiwi')" % key, "_redact_mapping({%r: 'kiwi'})[%r]" % (key, key)],
            ["_redact_value", "_redact_mapping"],
            edit_type="string_literal",
        )
    add(
        project,
        file,
        "_MAX_STR",
        "_MAX_STR =",
        500,
        "What integer is assigned to _MAX_STR?",
        ["len(_safe_repr('x' * 600))", "len(_redact_value('note', 'x' * 600))"],
        ["_safe_repr", "_redact_value"],
        pool="int",
    )
    add(
        project,
        file,
        "_MAX_SEQ",
        "_MAX_SEQ =",
        20,
        "What integer is assigned to _MAX_SEQ?",
        ["_safe_repr([7] * 50).count('7')", "_redact_value('note', [7] * 50).count('7')"],
        ["_safe_repr", "_redact_value"],
        pool="int",
    )
    project = "mnemosyne-oss/mnemosyne"
    file = "mnemosyne/core/llm_providers.py"
    items = [
        (
            '"default_model":',
            "MiniMax-M3",
            "['default_model']",
            "default_model('minimax')",
            "default_model",
            "string",
        ),
        (
            '"default_region":',
            "global_en",
            "['default_region']",
            "resolve_region('minimax')",
            "resolve_region",
            "region",
        ),
    ]
    for model, values in [
        (
            "MiniMax-M3",
            [("context_window", 1000000), ("input", 0.6), ("output", 2.4), ("cache_read", 0.12)],
        ),
        (
            "MiniMax-M2.7",
            [("context_window", 204800), ("input", 0.3), ("output", 1.2), ("cache_write", 0.375)],
        ),
    ]:
        for field, value in values:
            suffix = (
                "[%r]" % field
                if field == "context_window"
                else "['pricing_usd_per_million_tokens'][%r]" % field
            )
            items.append(
                (
                    '"' + field + '":',
                    value,
                    "['models'][%r]" % model + suffix,
                    "get_model_config('minimax', %r)" % model + suffix,
                    "get_model_config",
                    "int" if field == "context_window" else "float",
                )
            )
    for selector, value, lookup, call, target, pool in items:
        add(
            project,
            file,
            "PROVIDER_PRESETS",
            selector,
            value,
            "What is PROVIDER_PRESETS['minimax']%s?" % lookup,
            ["get_provider_preset('minimax')" + lookup, call],
            ["get_provider_preset", target],
            pool=pool,
        )
    commit = "70da7f96d6801c92e4c873453ed684730a106793"
    rows[-1] = dict(
        project=project,
        file="mnemosyne/core/entities.py",
        unit="ENTITY_EXTRACTION_STOP_WORDS",
        source_directory=str(ROOT / "sources/real_commits" / commit / "code"),
        q0="Does the ENTITY_EXTRACTION_STOP_WORDS literal include 'mnemosyne'? Answer True or False.",
        q0_expression="'mnemosyne' in ENTITY_EXTRACTION_STOP_WORDS",
        calls=["len(extract_entities_regex('Mnemosyne'))"],
        targets=["extract_entities_regex"],
        edit_type="constant_config",
        edit_origin="real_commit",
        edit_commit=commit,
        real_before='    "ai", "memory", "mnemosyne", "conversation", "fact",',
        real_after='    "ai", "memory", "conversation", "fact",',
    )
    project = "seyedehsanhadi/sloptrim"
    file = "scripts/detect.py"
    for point, letter in [
        (1072, "a"),
        (1378, "g"),
        (959, "o"),
        (65194, "v"),
        (1040, "A"),
        (1053, "H"),
        (1059, "Y"),
    ]:
        text = "'x\\u%04xx'" % point
        add(
            project,
            file,
            "CONFUSABLES",
            "0x%04X:" % point,
            letter,
            "What string is stored at CONFUSABLES[0x%04X]?" % point,
            ["_fold_run(" + text + ")", "_fold_homoglyphs(" + text + ")"],
            ["_fold_run", "_fold_homoglyphs"],
            pool="letter",
            edit_type="string_literal",
        )
    add(
        project,
        file,
        "_band",
        'return "clean"',
        "clean",
        "In _band, what string is returned by the first return statement?",
        ["ai_tell_score({}, 'hello', {}, {}, {})['band']"],
        ["ai_tell_score"],
        edit_type="return_literal",
    )
    add(
        project,
        file,
        "_band",
        "if score <= 20:",
        20,
        "What numeric threshold is used in the first if condition of _band?",
        ["ai_tell_score({}, 'hello', {'cv': 0.225}, {}, {})['band']"],
        ["ai_tell_score"],
        pool="band_threshold",
        edit_type="branch_threshold",
    )
    add(
        project,
        file,
        "MAX_SAMPLES",
        "MAX_SAMPLES =",
        3,
        "What integer is assigned to MAX_SAMPLES?",
        ["len(samples('a a a a a a a a', 'a'))"],
        ["samples"],
        pool="sample_count",
        edit_type="constant_config",
    )
    project = "alexzhang13/rlm"
    file = "rlm/utils/token_utils.py"
    for model, value in [
        ("gpt-5-nano", 272000),
        ("gpt-4o-mini", 128000),
        ("gpt-4-32k", 32768),
        ("gemini-1.0-pro", 30720),
    ]:
        add(
            project,
            file,
            "MODEL_CONTEXT_LIMITS",
            '"' + model + '":',
            value,
            "What integer is MODEL_CONTEXT_LIMITS[%r]?" % model,
            ["get_context_limit(%r)" % model],
            ["get_context_limit"],
            pool="int",
        )
    file = "rlm/environments/base_env.py"
    for occurrence, entry in [(0, "{'tool': 7}"), (1, "7")]:
        add(
            project,
            file,
            "parse_tool_entry",
            "description=None)",
            None,
            "In parse_tool_entry, what literal is passed as description when %s?"
            % (
                "entry is a dict containing 'tool' but no 'description' key"
                if occurrence == 0
                else "entry is the integer 7"
            ),
            [
                "parse_custom_tools({'probe': %s})[0].description" % entry,
                "format_tools_for_prompt({'probe': %s})" % entry,
            ],
            ["parse_custom_tools", "format_tools_for_prompt"],
            edit_type="default_value",
            occurrence=occurrence,
        )
    project = "mitsuhiko/sloppy-xml-py"
    file = "sloppy_xml.py"
    for selector, value, question, literal, pool, kind in [
        (
            "code_point = int(entity_name[1:], 16)",
            16,
            "What base argument is passed to int for hexadecimal numeric entities in _resolve_entity?",
            "&#x41;",
            "radix",
            "constant_config",
        ),
        (
            "if 0 <= code_point <= 0x10FFFF:",
            1114111,
            "What is the upper numeric literal bound on code_point in _resolve_entity? Copy its notation as written.",
            "&#65;",
            "int",
            "branch_threshold",
        ),
        (
            'if entity_name.startswith("x")',
            "x",
            "What string is the argument of the first startswith call in _resolve_entity?",
            "&#x41;",
            "letter",
            "string_literal",
        ),
    ]:
        add(
            project,
            file,
            "_resolve_entity",
            selector,
            value,
            question,
            [
                "_resolve_entities_in_text(%r).isalpha()" % literal,
                "_parse_attributes(%r)['v'].isalpha()" % ('v="' + literal + '"'),
            ],
            ["_resolve_entities_in_text", "_parse_attributes"],
            pool=pool,
            edit_type=kind,
        )
    project = "LukasNiessen/ArchUnitPython"
    file = "src/archunitpython/common/pattern_matching.py"
    add(
        project,
        file,
        "normalize_path",
        "return path.replace",
        "/",
        "What is the second string argument to replace in normalize_path?",
        ["extract_filename(r'src\\worker.py')"],
        ["extract_filename"],
        pool="separator",
        edit_type="string_literal",
    )
    assert len(rows) == 40
    return rows
