from simview_app.pulse_program.ppg_gradients import with_gradient_list_indices


def test_gradient_pointer_store_and_restore_across_adc_blocks():
    parameters = {"phaseEncode": [0., 10., 20., 30.]}
    records = [{"text": command} for command in (
        "phaseEncode.inc",
        "phaseEncode.store",
        "phaseEncode.inc",
        "ADC_END(job0)",
        "grad_ramp{0,phaseEncode,0}",
        "phaseEncode.restore",
        "grad_ramp{0,phaseEncode,0}",
    )]
    continuation = {}
    first = with_gradient_list_indices(records[:4], parameters, parameters, continuation=continuation)
    second = with_gradient_list_indices(records[4:], parameters, parameters, continuation=continuation)
    assert first + second == with_gradient_list_indices(records, parameters, parameters)
    assert [record["gradient_list_indices"]["phaseEncode"] for record in second] == [2, 2, 1]
