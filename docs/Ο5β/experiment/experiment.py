"""Reproducible synthetic group-held-out validation of timing features.

Run with Python 3 + NumPy. No external datasets, audio, sklearn, or network.
All experiment outputs have an ``experiment-`` prefix beside this script.
This is a controlled feature/implementation test, not a Kairos validation.
"""
from __future__ import annotations
import argparse
import csv
import json
import platform
from pathlib import Path
import numpy as np

SEED = 20261129
SPLIT_SEED = 7919
PERMUTATION_SEED = 314159
BOOTSTRAP_SEED = 271828
GROUPS = 100
DECISIONS = 128
FOLDS = 5
RIDGE = 0.001
BOOTSTRAPS = 4000
FEATURE_NAMES = [
    'sequence_index_div_64', 'sin_sequence_div_4', 'cos_sequence_div_4',
    'sin_sequence_div_16', 'cos_sequence_div_16',
    'log_observed_gap_seconds', 'log1p_elapsed_seconds',
    'sin_current_phase', 'cos_current_phase',
]
MODELS = {
    'S': [0, 1, 2, 3, 4],
    'S_G': [0, 1, 2, 3, 4, 5],
    'S_T': [0, 1, 2, 3, 4, 6],
    'S_W': [0, 1, 2, 3, 4, 5, 6],
    'S_P': [0, 1, 2, 3, 4, 7, 8],
    'S_W_P': list(range(9)),
    'S_W_P_within_session_label_permutation': list(range(9)),
    'S_W_P_global_label_permutation': list(range(9)),
}


def sigmoid(x):
    return np.exp(-np.logaddexp(0.0, -np.asarray(x)))


def generate(seed=SEED, groups=GROUPS, decisions=DECISIONS):
    """Every session has unique speaker/story IDs; no identity crosses folds.

    At decision i, gap_i and elapsed_i have already been observed. The target
    is the NEXT synthetic event's binary class, generated from this prefix.
    There is no look-ahead to the next gap. Fixed transforms have no fitted
    population statistics. Hidden nuisance and label draws use separate RNGs.
    """
    xs=[]; gids=[]; main=[]; null=[]; oracles_main=[]; oracles_null=[]; records=[]
    for g, ss in enumerate(np.random.SeedSequence(seed).spawn(groups)):
        feature_ss, nuisance_ss, main_ss, null_ss = ss.spawn(4)
        rf=np.random.default_rng(feature_ss); rn=np.random.default_rng(nuisance_ss)
        rm=np.random.default_rng(main_ss); rz=np.random.default_rng(null_ss)
        index=np.arange(decisions, dtype=float)
        log_tempo_offset=rf.normal(0, .15)
        log_gap=np.log(.5)+log_tempo_offset+.55*rf.normal(size=decisions)
        gap=np.exp(log_gap); elapsed=np.cumsum(gap)
        initial_phase=rf.uniform(0,2*np.pi); period=rf.uniform(5,9)
        phase=initial_phase+2*np.pi*elapsed/period
        speaker_nuisance=rn.normal(0,.35); story_nuisance=rn.normal(0,.25)
        nuisance=speaker_nuisance+story_nuisance
        pos=(index-63.5)/64
        gap_signal=(log_gap-np.log(.5))/.55
        eta_main=-.25+.45*pos+1.15*gap_signal+1.0*np.sin(phase)+nuisance
        eta_null=-.25+.45*pos+nuisance
        pm=sigmoid(eta_main); pn=sigmoid(eta_null)
        ym=rm.binomial(1,pm); yn=rz.binomial(1,pn)
        x=np.column_stack([index/64,np.sin(index/4),np.cos(index/4),
                           np.sin(index/16),np.cos(index/16),log_gap,
                           np.log1p(elapsed),np.sin(phase),np.cos(phase)])
        xs.append(x);gids.extend([g]*decisions);main.extend(ym);null.extend(yn)
        oracles_main.extend(pm);oracles_null.extend(pn)
        for i in range(decisions):
            records.append({
                'session_id':g,'speaker_id':f'speaker_{g:03d}',
                'story_id':f'story_{g:03d}','decision_index':i,
                'observed_gap_seconds':float(gap[i]),'elapsed_seconds':float(elapsed[i]),
                'current_phase_radians':float(phase[i]),'oscillator_period_seconds':float(period),
                'initial_phase_radians':float(initial_phase),
                'target_main':int(ym[i]),'target_timing_null':int(yn[i]),
                'oracle_probability_main':float(pm[i]),'oracle_probability_timing_null':float(pn[i]),
                'hidden_speaker_nuisance_AUDIT_ONLY':float(speaker_nuisance),
                'hidden_story_nuisance_AUDIT_ONLY':float(story_nuisance),
            })
    return {'X':np.vstack(xs),'groups':np.asarray(gids),
            'targets':{'main':np.asarray(main,dtype=float),'timing_null':np.asarray(null,dtype=float)},
            'oracle':{'main':np.asarray(oracles_main),'timing_null':np.asarray(oracles_null)},
            'records':records}


def logistic_fit(x,y,ridge=RIDGE,max_iter=100,tol=1e-8):
    """Newton fit of mean log loss + ridge/2 ||non-intercept coefficients||².

    Scaling is fitted using the supplied TRAINING matrix only. A line search
    makes the numerical solver robust without any validation-label selection.
    """
    mean=x.mean(axis=0); scale=x.std(axis=0)
    scale=np.where(scale<1e-12,1.,scale)
    z=np.column_stack([np.ones(len(x)),(x-mean)/scale])
    beta=np.zeros(z.shape[1]); penalty=np.ones(z.shape[1]);penalty[0]=0
    def objective(b):
        eta=z@b
        return float(np.mean(np.logaddexp(0,eta)-y*eta)+ridge/2*np.sum(penalty*b*b))
    for iteration in range(1,max_iter+1):
        p=sigmoid(z@beta)
        gradient=z.T@(p-y)/len(y)+ridge*penalty*beta
        if np.max(np.abs(gradient))<tol:break
        weight=np.maximum(p*(1-p),1e-12)
        hessian=(z.T*weight)@z/len(y)+ridge*np.diag(penalty)
        step=np.linalg.solve(hessian,gradient)
        before=objective(beta); rate=1.
        while rate>2**-30:
            candidate=beta-rate*step
            if objective(candidate)<=before-1e-4*rate*float(gradient@step):break
            rate*=.5
        beta=candidate
    final_gradient=z.T@(sigmoid(z@beta)-y)/len(y)+ridge*penalty*beta
    if not np.all(np.isfinite(beta)):raise RuntimeError('Non-finite fitted coefficients')
    if np.max(np.abs(final_gradient))>2e-7:raise RuntimeError('Optimizer did not converge')
    return {'mean':mean,'scale':scale,'beta':beta,'iterations':iteration,
            'max_gradient':float(np.max(np.abs(final_gradient)))}


def predict(fit,x):
    z=np.column_stack([np.ones(len(x)),(x-fit['mean'])/fit['scale']])
    return sigmoid(z@fit['beta'])


def loss_arrays(y,p):
    p=np.clip(p,1e-12,1-1e-12)
    return {'log_loss':-(y*np.log(p)+(1-y)*np.log1p(-p)),
            'brier':(p-y)**2,'accuracy':((p>=.5)==y).astype(float)}


def means(y,p):
    return {k:float(v.mean()) for k,v in loss_arrays(y,p).items()}


def logit(p):
    p=np.clip(p,1e-12,1-1e-12)
    return np.log(p)-np.log1p(-p)


def prediction_diagnostics(predictions,groups,split_groups):
    """Shared-row OOF output diagnostics; not latent semantic geometry."""
    f={name:logit(p) for name,p in predictions.items()}
    dg=f['S_G']-f['S'];dw=f['S_W']-f['S'];dp=f['S_P']-f['S']
    interaction=f['S_W_P']-f['S_W']-f['S_P']+f['S']
    joint_shift=f['S_W_P']-f['S']
    def cosine(a,b):
        den=np.linalg.norm(a)*np.linalg.norm(b)
        return float(a@b/den) if den>0 else None
    def summary(take):
        a=dg[take];b=dp[take];w=dw[take];v=interaction[take];j=joint_shift[take]
        return {'decisions':int(take.sum()),'groups':int(len(np.unique(groups[take]))),
            'gap_phase_shift_cosine':cosine(a,b),
            'gap_phase_shift_centered_correlation':cosine(a-a.mean(),b-b.mean()),
            'wallgap_phase_shift_cosine':cosine(w,b),
            'wallgap_phase_shift_centered_correlation':cosine(w-w.mean(),b-b.mean()),
            'factorial_logit_interaction_rms':float(np.sqrt(np.mean(v*v))),
            'factorial_logit_interaction_mean_absolute':float(np.mean(np.abs(v))),
            'factorial_logit_interaction_signed_mean':float(v.mean()),
            'joint_shift_rms':float(np.sqrt(np.mean(j*j))),
            'interaction_to_joint_shift_rms_ratio':float(np.sqrt(np.mean(v*v)/np.mean(j*j))) if np.mean(j*j)>0 else None}
    return {'population':'All common held-out decision rows; each row predicted only by its group-excluding fold model.',
        'shift_definitions':'dG=logit(p_S_G)-logit(p_S); dW=logit(p_S_W)-logit(p_S); dP=logit(p_S_P)-logit(p_S).',
        'interaction_definition':'I=logit(p_S_W_P)-logit(p_S_W)-logit(p_S_P)+logit(p_S).',
        'interpretation':'Empirical output dependence on this OOF population, not a semantic concept Gram matrix K, representation orthogonality, causal independence, or proof. Models are separately refitted; nonzero I can arise through omitted-variable effects/logistic non-collapsibility even though the generating conditional logit is additive.',
        'all_rows':summary(np.ones(len(groups),dtype=bool)),
        'per_fold':[{'fold':k+1,**summary(np.isin(groups,gs))} for k,gs in enumerate(split_groups)]}


def group_bootstrap_difference(reference,candidate,group_ids,seed):
    # Positive gain means candidate is better for loss and Brier.
    values=np.array([(reference[group_ids==g]-candidate[group_ids==g]).mean()
                     for g in np.unique(group_ids)])
    rng=np.random.default_rng(seed)
    sampled=rng.integers(0,len(values),size=(BOOTSTRAPS,len(values)))
    boots=values[sampled].mean(axis=1)
    ci=np.quantile(boots,[.025,.975])
    return {'mean_gain':float(values.mean()),'ci95_percentile':[float(ci[0]),float(ci[1])],
            'groups':int(len(values)),'positive_group_fraction':float(np.mean(values>0))}


def write_csv(path,rows):
    with path.open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)


def run(out_dir,seed=SEED):
    out_dir.mkdir(parents=True,exist_ok=True)
    data=generate(seed);x=data['X'];gids=data['groups']
    split_groups=np.array_split(np.random.default_rng(SPLIT_SEED).permutation(GROUPS),FOLDS)
    fold_rows=[]; group_rows=[]; summary={};comparisons={}; fit_audit=[];diagnostics={}
    all_predictions={}
    for condition_index,(condition,y) in enumerate(data['targets'].items()):
        summary[condition]={};all_predictions[condition]={}
        for model_index,(model,columns) in enumerate(MODELS.items()):
            oof=np.full(len(y),np.nan)
            for fold,test_groups in enumerate(split_groups):
                test=np.isin(gids,test_groups);train=~test
                assert set(gids[train]).isdisjoint(set(gids[test]))
                # IDs map one-to-one to sessions, so speaker and story overlap are also zero.
                train_index=np.flatnonzero(train); y_train=y[train].copy()
                if model.endswith('within_session_label_permutation'):
                    for g in np.unique(gids[train]):
                        local=np.flatnonzero(gids[train_index]==g)
                        prng=np.random.default_rng(np.random.SeedSequence(
                            [PERMUTATION_SEED,condition_index,fold,int(g)]))
                        y_train[local]=y_train[local][prng.permutation(len(local))]
                elif model.endswith('global_label_permutation'):
                    prng=np.random.default_rng(np.random.SeedSequence(
                        [PERMUTATION_SEED,condition_index,fold,999999]))
                    y_train=y_train[prng.permutation(len(y_train))]
                fit=logistic_fit(x[train][:,columns],y_train)
                predicted=predict(fit,x[test][:,columns]);oof[test]=predicted
                fold_rows.append({'condition':condition,'model':model,'fold':fold+1,
                    'train_groups':int(len(np.unique(gids[train]))),'test_groups':int(len(test_groups)),
                    'train_decisions':int(train.sum()),'test_decisions':int(test.sum()),
                    'test_prevalence':float(y[test].mean()),**means(y[test],predicted),
                    'fit_iterations':fit['iterations'],'fit_max_gradient':fit['max_gradient']})
                fit_audit.append({'condition':condition,'model':model,'fold':fold+1,
                    'feature_names':[FEATURE_NAMES[c] for c in columns],
                    'training_mean':fit['mean'].tolist(),'training_scale':fit['scale'].tolist(),
                    'coefficients_with_intercept':fit['beta'].tolist()})
            assert np.all(np.isfinite(oof))
            all_predictions[condition][model]=oof
            summary[condition][model]=means(y,oof)
            for g in range(GROUPS):
                take=gids==g
                group_rows.append({'condition':condition,'model':model,'session_id':g,
                    'fold':1+next(f for f,gs in enumerate(split_groups) if g in gs),
                    'decisions':int(take.sum()),**means(y[take],oof[take])})
        summary[condition]['oracle_privileged_reference']=means(y,data['oracle'][condition])
        diagnostics[condition]=prediction_diagnostics(all_predictions[condition],gids,split_groups)
        comparisons[condition]={}
        pairs=[('S','S_W'),('S','S_P'),('S','S_W_P'),('S_W','S_W_P'),('S_P','S_W_P'),
               ('S','S_W_P_within_session_label_permutation'),
               ('S','S_W_P_global_label_permutation'),('S','S_G'),('S','S_T'),('S_G','S_W')]
        for pair_index,(reference,candidate) in enumerate(pairs):
            comparisons[condition][candidate+'_versus_'+reference]={}
            lr=loss_arrays(y,all_predictions[condition][reference])
            lc=loss_arrays(y,all_predictions[condition][candidate])
            for metric_index,metric in enumerate(['log_loss','brier']):
                bs=np.random.SeedSequence([BOOTSTRAP_SEED,condition_index,pair_index,metric_index])
                comparisons[condition][candidate+'_versus_'+reference][metric]=group_bootstrap_difference(lr[metric],lc[metric],gids,bs)
    result={
        'status':'completed_synthetic_validation_only',
        'versions':{'python':platform.python_version(),'numpy':np.__version__},
        'seeds':{'generation':seed,'group_split':SPLIT_SEED,'label_permutation':PERMUTATION_SEED,'bootstrap':BOOTSTRAP_SEED},
        'design':{
            'project_scope':'Ancillary synthetic feature-recovery test only. It does not execute prototype stages 0–6, train a Transformer on TinyStories, or consume any real or held-out project stories/audio.',
            'groups':GROUPS,'decisions_per_group':DECISIONS,'total_decisions':GROUPS*DECISIONS,'folds':FOLDS,
            'group_definition':'One session with a unique speaker and a unique story. Neither identity appears in another session or fold.',
            'target':'Binary class of the next synthetic event, predicted after observing the current event gap and clock phase. Not a forecast of an unobserved future gap.',
            'main_logit':'-0.25 + 0.45*((i-63.5)/64) + 1.15*((log(gap_i)-log(0.5))/0.55) + sin(phase_i) + speaker_nuisance + story_nuisance',
            'null_logit':'-0.25 + 0.45*((i-63.5)/64) + speaker_nuisance + story_nuisance',
            'gap_generation':'log(gap_i)=log(0.5)+Normal_group(0,0.15^2)+Normal_event(0,0.55^2)',
            'phase_generation':'phase_i=initial_phase+2*pi*elapsed_i/period; initial_phase Uniform(0,2*pi), period Uniform(5,9) seconds, known at session initialization.',
            'nuisance_generation':'Independent hidden speaker Normal(0,0.35^2) and story Normal(0,0.25^2). Independent RNG from features and targets.',
            'feature_limit':'Group/speaker/story IDs, oracle probabilities and nuisance audit fields never enter predictors.',
            'factorial':'S position backbone, W observed log gap plus log1p elapsed time, P sine/cosine of current phase. S, S_W, S_P, S_W_P use additive logistic predictors without feature interactions. S_G and S_T separately isolate log gap and log1p elapsed time.',
            'phase_interpretation':'Phase is a causal oscillator transform using known initial phase and period. P encodes that public oscillator configuration; W does not separately include those configuration values. The comparison concerns these feature blocks, not a pure re-encoding of identical information. It does not demonstrate physical synchronization or superiority to an expressive time model given the same oscillator configuration.',
            'permutation_controls':'Two controls retain full features. Within-session shuffling of TRAIN labels preserves each session class count and can retain cross-session tempo/class-mean association. Global shuffling of all TRAIN labels destroys that association as well. Test labels remain untouched in both.',
            'control_development_disclosure':'The within-session diagnostic was run first and retained a small benefit. Because that permutation preserves tempo/class-mean structure, a global-training-label control was added and both are reported; no outcome was hidden or used for hyperparameter selection.',
        },
        'training':{'estimator':'L2-penalized binary logistic regression, intercept unpenalized',
            'baseline_scope':'The sequence baseline is a logistic feature model, not a trained Transformer. Results compare fixed feature representations and cannot establish a Transformer architecture advantage.',
            'objective':'mean log loss + 0.001/2 * squared L2 norm of standardized non-intercept coefficients',
            'normalization':'Training-fold mean and population standard deviation only; applied unchanged to held-out groups.',
            'hyperparameter_selection':'None: feature sets and ridge fixed in code before evaluation; no test-based selection.',
            'solver':'Newton iteration with backtracking, maximum 100 iterations, gradient tolerance 1e-8'},
        'split':{'test_group_ids_per_fold':[a.tolist() for a in split_groups],
            'session_speaker_story_overlap_between_train_and_test':0},
        'aggregate_oof_metrics':summary,
        'oof_prediction_diagnostics':diagnostics,
        'metric_definitions':{'log_loss':'Mean -y*log(p)-(1-y)*log(1-p), nats per decision.',
            'brier':'Mean (p-y)^2 for the one binary event probability; not the sum over both class probabilities, which would be twice this value.',
            'accuracy':'Fraction correct at probability threshold 0.5. No threshold tuning.'},
        'paired_group_bootstrap':{'replicates':BOOTSTRAPS,'level':'session/speaker/story group; each group weighted equally',
            'interval':'95% percentile interval over paired group mean metric gains; positive = candidate better',
            'limitations':'Conditional on this one synthetic sample and its fitted out-of-fold predictors. No model refitting inside bootstrap; overlapping CV training sets and generator uncertainty are not fully represented. Not a real-world confidence interval.',
            'comparisons':comparisons},
        'falsification':[
            'Under the signal generator, failure of W to improve over S or of the joint model to improve over W would fail the corresponding positive-control feature-recovery check.',
            'Persistent timing gains under the timing-null generator would require investigation for leakage, confounding, finite-sample false positives, or model-selection artifacts.',
            'The global-training-label permutation should lose signal. Within-session permutation is only a partial control: it preserves class-count/tempo associations and cannot be expected to yield a pure chance predictor.',
            'These controls cannot falsify or verify real Kairos claims, synchronization, speech quality, privacy guarantees, or real-time hardware performance.',
        ],
        'fit_audit':fit_audit,
    }
    (out_dir/'experiment-results.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    write_csv(out_dir/'experiment-folds.csv',fold_rows)
    write_csv(out_dir/'experiment-groups.csv',group_rows)
    write_csv(out_dir/'experiment-data.csv',data['records'])
    diagnostic_rows=[]
    for condition,values in diagnostics.items():
        diagnostic_rows.append({'condition':condition,'scope':'all_oof','fold':0,**values['all_rows']})
        for row in values['per_fold']:
            diagnostic_rows.append({'condition':condition,'scope':'fold',**row})
    write_csv(out_dir/'experiment-diagnostics.csv',diagnostic_rows)
    doc=make_document(result)
    (out_dir/'experiment-methods.md').write_text(doc,encoding='utf-8')
    print(json.dumps({'aggregate':summary,'diagnostics':diagnostics,'comparisons':comparisons,
        'outputs':[str((out_dir/f).resolve()) for f in ['experiment-results.json','experiment-folds.csv','experiment-groups.csv','experiment-data.csv','experiment-methods.md']]},ensure_ascii=True))
    return result


def make_document(result):
    conditions={'main':'Με χρονικό σήμα','timing_null':'Χωρίς χρονικό σήμα'}
    names={'S':'Θέση','S_G':'Θέση και κενό','S_T':'Θέση και συνολικός χρόνος',
           'S_W':'Θέση και χρόνος','S_P':'Θέση και φάση','S_W_P':'Θέση, χρόνος και φάση',
           'S_W_P_within_session_label_permutation':'Μετάθεση ετικετών εντός συνόδου',
           'S_W_P_global_label_permutation':'Καθολική μετάθεση ετικετών',
           'oracle_privileged_reference':'Πιθανότητες της γεννήτριας'}
    def number(n):
        return f'{n:.6f}'.replace('.',',')
    aggregate=result['aggregate_oof_metrics']
    method="""# Συνθετικός έλεγχος χρονικών χαρακτηριστικών

Το πείραμα εξετάζει αν μια λογιστική παλινδρόμηση ανακτά χρονικά σήματα που έχουν εισαχθεί εσκεμμένα σε συνθετικές ακολουθίες. Τα στάδια ανάπτυξης του πρωτοτύπου και η χρήση πραγματικών ιστοριών ή ήχου ανήκουν σε χωριστό πρωτόκολλο.

## Δεδομένα και κατασκευή ετικετών

Κάθε μία από τις 100 συνόδους έχει δικό της ομιλητή, δική της ιστορία και 128 αποφάσεις. Κατά την απόφαση είναι γνωστά το προηγούμενο χρονικό κενό και η παρούσα φάση. Ζητείται η δυαδική κλάση του επόμενου γεγονότος. Για τη θέση $i$ και το κενό $\\delta_i$ ορίζονται $z_i=(i-63{,}5)/64$ και $x_i=(\\ln\\delta_i-\\ln 0{,}5)/0{,}55$.

Στην κύρια συνθήκη η γεννήτρια υπολογίζει $a_i=-0{,}25+0{,}45z_i+1{,}15x_i+\\sin\\phi_i+b_1+b_2$, θέτει $p_i=(1+e^{-a_i})^{-1}$ και παράγει ετικέτα 1 με πιθανότητα $p_i$. Στη συνθήκη χωρίς χρονικό σήμα αφαιρούνται οι όροι του κενού και της φάσης. Οι δύο ανεξάρτητοι κρυφοί όροι του ομιλητή και της ιστορίας έχουν κανονική κατανομή και τυπικές αποκλίσεις 0,35 και 0,25. Ο λογάριθμος του κενού έχει μέση τιμή $\\ln 0{,}5$, ανεξάρτητη μετατόπιση ανά σύνοδο με τυπική απόκλιση 0,15 και ανεξάρτητο θόρυβο ανά γεγονός με τυπική απόκλιση 0,55.

Το γνωστό ρολόι δίνει $\\phi_i=\\phi_0+2\\pi t_i/P$, όπου $t_i$ είναι ο συσσωρευμένος χρόνος. Η αρχική φάση και η περίοδος κληρώνονται ομοιόμορφα στα διαστήματα από 0 έως $2\\pi$ και από 5 έως 9 δευτερόλεπτα αντίστοιχα. Είναι γνωστές από την έναρξη. Η παράσταση της φάσης περιλαμβάνει αυτή τη διαμόρφωση του ρολογιού, ενώ η παράσταση του συσσωρευμένου χρόνου και του κενού τη στερείται.

## Μοντέλα και έλεγχοι

Η βασική πρόβλεψη χρησιμοποιεί την κανονικοποιημένη θέση $i/64$ και τα ημίτονα και συνημίτονα των $i/4$ και $i/16$. Ο χρονικός κλάδος προσθέτει $\\ln\\delta_i$ και $\\ln(1+t_i)$, ο κλάδος φάσης τα $\\sin\\phi_i$ και $\\cos\\phi_i$. Η πλήρης πρόβλεψη συνδυάζει προσθετικά τα δύο ζεύγη. Δύο ακόμη εκδοχές απομονώνουν το κενό και τον συσσωρευμένο χρόνο. Η σύγκριση χρησιμοποιεί τις ίδιες συναρτήσεις πρόβλεψης και διαφορετικά διαθέσιμα χαρακτηριστικά.

Η πενταπλή διασταυρούμενη επικύρωση αφήνει κάθε φορά 20 ολόκληρες συνόδους για αξιολόγηση. Τα σύνολα εκπαίδευσης και αξιολόγησης έχουν διαφορετικούς ομιλητές και ιστορίες. Η τυποποίηση των χαρακτηριστικών υπολογίζεται μόνο στις συνόδους εκπαίδευσης. Οι κρυφοί όροι, τα αναγνωριστικά και οι αληθείς πιθανότητες αποκλείονται από τα χαρακτηριστικά. Η μέθοδος του Νεύτωνα με αναζήτηση βήματος ελαχιστοποιεί τη μέση λογαριθμική απώλεια με ποινή $0{,}001\\lVert\\beta\\rVert_2^2/2$ στους συντελεστές, χωρίς ποινή στον σταθερό όρο. Οι ρυθμίσεις καθορίστηκαν πριν από την αξιολόγηση.

Οι έλεγχοι μετάθεσης κρατούν τα χαρακτηριστικά σταθερά και ανακατανέμουν μόνο τις ετικέτες εκπαίδευσης. Η μετάθεση εντός συνόδου διατηρεί τις συχνότητες κλάσεων ανά σύνοδο και μπορεί να διατηρεί συσχέτιση ανάμεσα στον ρυθμό και τη μέση ετικέτα. Εκτελέστηκε πρώτη και έδειξε μικρό υπόλοιπο όφελος. Αυτό οδήγησε στην προσθήκη καθολικής μετάθεσης, η οποία διαταράσσει και τις συσχετίσεις μεταξύ συνόδων. Οι δύο έλεγχοι αναφέρονται χωριστά.

## Μετρήσεις της συνθετικής εκτέλεσης

Η λογαριθμική απώλεια χρησιμοποιεί τον φυσικό λογάριθμο. Το μέσο τετραγωνικό σφάλμα είναι ο μέσος όρος της ποσότητας $(p-y)^2$ για την πιθανότητα της μίας δυαδικής κλάσης. Το ποσοστό ορθών προβλέψεων χρησιμοποιεί κατώφλι 0,5. Η γραμμή με τις πιθανότητες της γεννήτριας αποτυπώνει την αναφορά με προνομιακή γνώση των κρυφών όρων.
"""
    lines=[method,'| Συνθήκη | Μοντέλο | Λογαριθμική απώλεια | Μέσο τετραγωνικό σφάλμα | Αναλογία ορθών προβλέψεων |','|---|---|---:|---:|---:|']
    for cond, models in aggregate.items():
        for model,values in models.items():
            metrics=' | '.join(number(values[k]) for k in ('log_loss','brier','accuracy'))
            lines.append(f'| {conditions[cond]} | {names[model]} | {metrics} |')
    lines.extend(['','## Αβεβαιότητα ανά σύνοδο','','Κάθε σύνοδος έχει ίσο βάρος. Οι ζευγαρωμένες διαφορές της λογαριθμικής απώλειας επαναδειγματοληπτούνται 4.000 φορές. Θετική τιμή δηλώνει μικρότερη απώλεια της πρώτης εκδοχής. Τα όρια είναι τα εκατοστημόρια 2,5 και 97,5 της επαναδειγματοληψίας. Η εκτίμηση αφορά αυτές τις συνόδους και τις σταθερές, ήδη προσαρμοσμένες προβλέψεις. Η επικάλυψη των συνόλων εκπαίδευσης και η αβεβαιότητα της γεννήτριας χρειάζονται χωριστή αποτίμηση.','','| Συνθήκη | Πρώτη εκδοχή έναντι δεύτερης | Διαφορά | Διάστημα 95% |','|---|---|---:|---|'])
    for cond,pairs in result['paired_group_bootstrap']['comparisons'].items():
        for pair,metrics in pairs.items():
            candidate, baseline=pair.split('_versus_')
            vals=metrics['log_loss']
            low,high=vals['ci95_percentile']
            lines.append(f"| {conditions[cond]} | {names[candidate]} έναντι {names[baseline]} | {number(vals['mean_gain'])} | {number(low)} έως {number(high)} |")
    lines.extend(['','## Σχέση μεταξύ μεταβολών των προβλέψεων','','Για κάθε εκδοχή υπολογίζεται ο λογάριθμος του λόγου των πιθανοτήτων απόφασης. Το συνημίτονο και η κεντραρισμένη συσχέτιση συγκρίνουν το διάνυσμα μεταβολής που προκαλεί το κενό με εκείνο που προκαλεί η φάση, στις ίδιες προβλέψεις εκτός εκπαίδευσης. Η παραγοντική αντίθεση $I$ αφαιρεί από την πλήρη πρόβλεψη τις δύο μεμονωμένες επεκτάσεις και προσθέτει τη βασική πρόβλεψη. Τα μοντέλα προσαρμόζονται χωριστά και η αντίθεση μπορεί να διαφέρει από το μηδέν ακόμη και όταν η γεννήτρια είναι προσθετική.','','| Συνθήκη | Συνημίτονο | Κεντραρισμένη συσχέτιση | Τετραγωνική μέση τιμή της αντίθεσης | Μέση απόλυτη αντίθεση |','|---|---:|---:|---:|---:|'])
    for cond,v in result['oof_prediction_diagnostics'].items():
        vals=v['all_rows']
        values=' | '.join(number(vals[k]) for k in ('gap_phase_shift_cosine','gap_phase_shift_centered_correlation','factorial_logit_interaction_rms','factorial_logit_interaction_mean_absolute'))
        lines.append(f'| {conditions[cond]} | {values} |')
    lines.extend(['','## Ερμηνεία και αναπαραγωγή','','Η πλήρης εκδοχή ανακτά το εσκεμμένο χρονικό σήμα στην κύρια συνθήκη. Η αντίστοιχη βελτίωση απουσιάζει όταν εξαιρεθούν οι χρονικοί όροι από τη γεννήτρια. Η συστηματική διατήρηση οφέλους στη δεύτερη συνθήκη ή μετά την καθολική μετάθεση θα απαιτούσε έλεγχο για συγχυτικούς παράγοντες ή διαρροή πληροφορίας. Το εύρημα περιορίζεται στα συγκεκριμένα συνθετικά δεδομένα.','',f"Οι αρχικές τιμές των γεννητριών είναι {result['seeds']['generation']} για τα δεδομένα, 7919 για την κατανομή σε ομάδες, 314159 για τις μεταθέσεις και 271828 για την επαναδειγματοληψία.",'','Από τη ρίζα της συλλογής εκτέλεσε την ακόλουθη εντολή. Το αρχείο αποτελεσμάτων περιέχει τις εκτιμήσεις και τους συντελεστές. Οι τέσσερις πίνακες δεδομένων περιέχουν αντίστοιχα τις αποφάσεις, τα αποτελέσματα ανά ομάδα επικύρωσης και ανά σύνοδο, καθώς και τους διαγνωστικούς ελέγχους.','','```sh','python -B experiment/experiment.py --out-dir rebuilt/experiment','```',''])
    return '\n'.join(lines)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out-dir',type=Path,default=Path(__file__).resolve().parent)
    parser.add_argument('--seed',type=int,default=SEED)
    args=parser.parse_args()
    run(args.out_dir,args.seed)
